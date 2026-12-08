#include "line_editor.h"

#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cwchar>
#include <iostream>

#include <fcntl.h>
#include <poll.h>
#include <unistd.h>

#ifdef CREEKDB_HAVE_LIBEDIT
#include <histedit.h>
#endif

namespace creekdb::shell {

namespace {
std::atomic<bool> interruptPending{false};
// Written by the signal handler, watched while waiting for input. The handler can run after the prompt
// and before the wait begins, and then no EINTR would ever tell the wait about it.
int wakePipe[2] = {-1, -1};
} // namespace

void LineEditor::notifyInterrupt() {
    interruptPending = true; // before the byte: a reader that finds the byte finds the flag
    if (wakePipe[1] >= 0) {
        const int saved = errno;
        const char byte = 1;
        const ssize_t written = ::write(wakePipe[1], &byte, 1); // full: the reader has enough to wake
        (void)written;
        errno = saved;
    }
}

#ifdef CREEKDB_HAVE_LIBEDIT

struct LineEditor::State {
    std::string historyFile;
    EditLine* el = nullptr;
    History* history = nullptr;
    std::string prompt;
    std::mbstate_t mbstate{};
};

namespace {

char* promptOf(EditLine* el) {
    void* data = nullptr;
    el_get(el, EL_CLIENTDATA, &data);
    return const_cast<char*>(static_cast<LineEditor::State*>(data)->prompt.c_str());
}

void drainWakePipe() {
    char bytes[64];
    while (wakePipe[0] >= 0 && ::read(wakePipe[0], bytes, sizeof(bytes)) > 0) {
    }
}

// Waits until stdin can be read; false when Ctrl-C came first.
bool waitForInput() {
    pollfd fds[2] = {{STDIN_FILENO, POLLIN, 0}, {wakePipe[0], POLLIN, 0}};
    while (true) {
        if (interruptPending) {
            return false;
        }
        if (::poll(fds, 2, -1) < 0) {
            if (errno == EINTR) {
                continue;
            }
            return true; // the read reports what is wrong
        }
        if (fds[1].revents != 0) {
            drainWakePipe();
            continue;
        }
        if (fds[0].revents != 0) {
            return true;
        }
    }
}

// Reads one character for libedit; a Ctrl-C ends the line with an error so that el_gets returns and the
// shell can drop the line.
int readChar(EditLine* el, wchar_t* out) {
    void* data = nullptr;
    el_get(el, EL_CLIENTDATA, &data);
    auto* state = static_cast<LineEditor::State*>(data);
    char bytes[MB_LEN_MAX];
    size_t have = 0;
    while (true) {
        if (!waitForInput()) {
            return -1;
        }
        char c;
        const ssize_t n = ::read(STDIN_FILENO, &c, 1);
        if (n == 0) {
            return 0;
        }
        if (n < 0) {
            if (errno == EINTR) {
                if (interruptPending) {
                    return -1;
                }
                continue;
            }
            return -1;
        }
        bytes[have++] = c;
        wchar_t wc;
        const size_t r = std::mbrtowc(&wc, bytes, have, &state->mbstate);
        if (r == static_cast<size_t>(-2) && have < sizeof(bytes)) {
            continue; // incomplete multi-byte character
        }
        if (r == static_cast<size_t>(-1) || r == static_cast<size_t>(-2)) {
            state->mbstate = std::mbstate_t{};
            *out = static_cast<unsigned char>(bytes[0]);
            return 1;
        }
        *out = wc;
        return 1;
    }
}

} // namespace

LineEditor::LineEditor(std::string historyFile) : state_(std::make_unique<State>()) {
    if (wakePipe[0] < 0 && ::pipe2(wakePipe, O_NONBLOCK | O_CLOEXEC) != 0) {
        wakePipe[0] = wakePipe[1] = -1; // poll ignores -1: EINTR alone, as without the pipe
    }
    state_->historyFile = std::move(historyFile);
    state_->history = history_init();
    HistEvent ev;
    history(state_->history, &ev, H_SETSIZE, 10000);
    history(state_->history, &ev, H_SETUNIQUE, 1);
    if (!state_->historyFile.empty()) {
        history(state_->history, &ev, H_LOAD, state_->historyFile.c_str());
    }
    state_->el = el_init("creekdb", stdin, stdout, stderr);
    el_set(state_->el, EL_CLIENTDATA, state_.get());
    el_set(state_->el, EL_PROMPT, &promptOf);
    el_set(state_->el, EL_EDITOR, "emacs");
    el_set(state_->el, EL_HIST, history, state_->history);
    el_set(state_->el, EL_GETCFN, &readChar);
    el_source(state_->el, nullptr); // ~/.editrc, if any
}

LineEditor::~LineEditor() {
    HistEvent ev;
    if (!state_->historyFile.empty()) {
        history(state_->history, &ev, H_SAVE, state_->historyFile.c_str());
    }
    el_end(state_->el);
    history_end(state_->history);
}

LineEditor::Status LineEditor::readLine(const std::string& prompt, std::string& line) {
    state_->prompt = prompt;
    // In this order: a Ctrl-C that comes between leaves the flag set.
    interruptPending = false;
    drainWakePipe();
    int count = 0;
    const char* text = el_gets(state_->el, &count);
    if (interruptPending) {
        interruptPending = false;
        el_reset(state_->el);
        std::fputs("^C\n", stdout);
        std::fflush(stdout);
        return Status::INTERRUPTED;
    }
    if (text == nullptr || count <= 0) {
        return Status::END_OF_INPUT;
    }
    line.assign(text, static_cast<size_t>(count));
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) {
        line.pop_back();
    }
    return Status::LINE;
}

void LineEditor::addHistory(const std::string& entry) {
    HistEvent ev;
    history(state_->history, &ev, H_ENTER, entry.c_str());
}

#else // plain input, no editing

struct LineEditor::State {};

LineEditor::LineEditor(std::string) : state_(std::make_unique<State>()) {}
LineEditor::~LineEditor() = default;

LineEditor::Status LineEditor::readLine(const std::string& prompt, std::string& line) {
    interruptPending = false;
    std::cout << prompt << std::flush;
    if (!std::getline(std::cin, line)) {
        if (interruptPending) {
            std::cin.clear();
            std::cout << "^C\n";
            return Status::INTERRUPTED;
        }
        return Status::END_OF_INPUT;
    }
    return Status::LINE;
}

void LineEditor::addHistory(const std::string&) {}

#endif

} // namespace creekdb::shell
