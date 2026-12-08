#pragma once

// A tiny HTTP/1.1 server for tests (extension repositories, mock LLM providers, remote files):
// serves files under a directory for GET / HEAD (with Range support) and answers POST requests
// with a handler. One connection at a time, "Connection: close".

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <sstream>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace creekdb::test {

class TestHttpServer {
public:
    struct Request {
        std::string method;
        std::string path;
        std::map<std::string, std::string> headers; // lower-case names
        std::string body;
    };
    struct Response {
        int status = 200;
        std::string contentType = "application/json";
        std::string body;
        std::string headers; // extra header lines, each ending in \r\n (Location: ...)
    };
    using Handler = std::function<Response(const Request&)>;

    explicit TestHttpServer(std::string root = "", Handler postHandler = {})
        : root_(std::move(root)), postHandler_(std::move(postHandler)) {
        fd_ = socket(AF_INET, SOCK_STREAM, 0);
        int yes = 1;
        setsockopt(fd_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;
        bind(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
        socklen_t len = sizeof(addr);
        getsockname(fd_, reinterpret_cast<sockaddr*>(&addr), &len);
        port_ = ntohs(addr.sin_port);
        listen(fd_, 16);
        thread_ = std::thread([this] { serve(); });
    }
    ~TestHttpServer() {
        stop_ = true;
        shutdown(fd_, SHUT_RDWR);
        close(fd_);
        thread_.join();
    }

    std::string url() const { return "http://127.0.0.1:" + std::to_string(port_); }
    // Answers GET / HEAD requests before the files are looked at (nullopt: serve files).
    void onGet(std::function<std::optional<Response>(const Request&)> handler) {
        std::lock_guard lock(mutex_);
        getHandler_ = std::move(handler);
    }
    std::vector<Request> requests() {
        std::lock_guard lock(mutex_);
        return requests_;
    }

private:
    static bool readRequest(int c, Request& r) {
        std::string data;
        char buf[8192];
        size_t headerEnd = std::string::npos;
        while ((headerEnd = data.find("\r\n\r\n")) == std::string::npos) {
            const ssize_t n = recv(c, buf, sizeof(buf), 0);
            if (n <= 0) {
                return false;
            }
            data.append(buf, static_cast<size_t>(n));
        }
        std::istringstream head(data.substr(0, headerEnd));
        std::string line;
        std::getline(head, line);
        std::istringstream first(line);
        first >> r.method >> r.path;
        while (std::getline(head, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            const auto colon = line.find(':');
            if (colon == std::string::npos) {
                continue;
            }
            std::string name = line.substr(0, colon);
            for (char& ch : name) {
                ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            }
            std::string value = line.substr(colon + 1);
            value.erase(0, value.find_first_not_of(' '));
            r.headers[name] = value;
        }
        r.body = data.substr(headerEnd + 4);
        const auto it = r.headers.find("content-length");
        const size_t length = it == r.headers.end() ? 0 : std::stoul(it->second);
        while (r.body.size() < length) {
            const ssize_t n = recv(c, buf, sizeof(buf), 0);
            if (n <= 0) {
                return false;
            }
            r.body.append(buf, static_cast<size_t>(n));
        }
        return true;
    }

    static void send(int c, int status, const std::string& type, const std::string& body, bool head,
        const std::string& extraHeaders = "") {
        std::string out = "HTTP/1.1 " + std::to_string(status) + (status < 300 ? " OK" : " Error") + "\r\n" +
                          "Content-Type: " + type + "\r\nContent-Length: " + std::to_string(body.size()) +
                          "\r\nAccept-Ranges: bytes\r\n" + extraHeaders + "Connection: close\r\n\r\n";
        if (!head) {
            out += body;
        }
        size_t sent = 0;
        while (sent < out.size()) {
            const ssize_t n = ::send(c, out.data() + sent, out.size() - sent, MSG_NOSIGNAL);
            if (n <= 0) {
                return;
            }
            sent += static_cast<size_t>(n);
        }
    }

    void handle(int c) {
        Request r;
        if (!readRequest(c, r)) {
            return;
        }
        {
            std::lock_guard lock(mutex_);
            requests_.push_back(r);
        }
        if (r.method == "POST" || r.method == "PUT") {
            if (!postHandler_) {
                send(c, 405, "text/plain", "no handler", false);
                return;
            }
            const Response response = postHandler_(r);
            send(c, response.status, response.contentType, response.body, false, response.headers);
            return;
        }
        std::function<std::optional<Response>(const Request&)> getHandler;
        {
            std::lock_guard lock(mutex_);
            getHandler = getHandler_;
        }
        if (getHandler) {
            if (auto response = getHandler(r)) {
                send(c, response->status, response->contentType, response->body, r.method == "HEAD", response->headers);
                return;
            }
        }
        const std::filesystem::path file = std::filesystem::path(root_) / r.path.substr(1, r.path.find('?') - 1);
        if (root_.empty() || !std::filesystem::is_regular_file(file)) {
            send(c, 404, "text/plain", "not found", r.method == "HEAD");
            return;
        }
        std::ifstream in(file, std::ios::binary);
        std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const auto range = r.headers.find("range");
        if (range != r.headers.end() && range->second.rfind("bytes=", 0) == 0) {
            const std::string spec = range->second.substr(6);
            const size_t dash = spec.find('-');
            const size_t from = std::stoul(spec.substr(0, dash));
            const size_t to = dash + 1 < spec.size() ? std::stoul(spec.substr(dash + 1)) : content.size() - 1;
            const std::string part = content.substr(from, to - from + 1);
            send(c, 206, "application/octet-stream", part, r.method == "HEAD",
                 "Content-Range: bytes " + std::to_string(from) + "-" + std::to_string(to) + "/" +
                     std::to_string(content.size()) + "\r\n");
            return;
        }
        // As static servers do: lets clients notice a change that keeps the length.
        send(c, 200, "application/octet-stream", content, r.method == "HEAD",
             "ETag: \"" + std::to_string(std::hash<std::string>{}(content)) + "\"\r\n");
    }

    void serve() {
        while (!stop_) {
            const int c = accept(fd_, nullptr, nullptr);
            if (c < 0) {
                continue;
            }
            handle(c);
            close(c);
        }
    }

    std::string root_;
    Handler postHandler_;
    std::function<std::optional<Response>(const Request&)> getHandler_;
    int fd_ = -1;
    int port_ = 0;
    std::atomic<bool> stop_{false};
    std::thread thread_;
    std::mutex mutex_;
    std::vector<Request> requests_;
};

} // namespace creekdb::test
