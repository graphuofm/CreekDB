// Drives the `creekdb` binary through a pseudo-terminal: prompts, multi-line statements, Ctrl-C,
// line editing, history recall with the Up arrow, persistent history; and in scripts: -c, -f, stdin
// and the output formats.
#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>

#include <poll.h>
#include <pty.h>
#include <sys/wait.h>
#include <termios.h>
#include <unistd.h>

#include "creekdb/version.h"

namespace {

class Terminal {
public:
    Terminal(const std::string& historyFile) {
        pid_ = forkpty(&fd_, nullptr, nullptr, nullptr);
        if (pid_ == 0) {
            execl(CREEKDB_SHELL_PATH, CREEKDB_SHELL_PATH, "--gpu-memory", "1GiB", "--history", historyFile.c_str(),
                  static_cast<char*>(nullptr));
            _exit(127);
        }
    }
    ~Terminal() {
        if (pid_ > 0) {
            int status = 0;
            if (waitpid(pid_, &status, WNOHANG) == 0) {
                kill(pid_, SIGKILL);
                waitpid(pid_, &status, 0);
            }
            close(fd_);
        }
    }
    bool started() const { return pid_ > 0; }

    // Reads until `text` appears in the output or the timeout passes.
    bool waitFor(const std::string& text, int timeoutMs = 60000) {
        const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
        while (output_.find(text, scanned_) == std::string::npos) {
            const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(end - std::chrono::steady_clock::now());
            if (left.count() <= 0) {
                return false;
            }
            pollfd p{fd_, POLLIN, 0};
            if (poll(&p, 1, static_cast<int>(left.count())) <= 0) {
                return false;
            }
            char buf[4096];
            const ssize_t n = read(fd_, buf, sizeof(buf));
            if (n <= 0) {
                return false;
            }
            output_.append(buf, static_cast<size_t>(n));
        }
        scanned_ = output_.find(text, scanned_) + text.size();
        return true;
    }
    void send(const std::string& keys) { ASSERT_EQ(write(fd_, keys.data(), keys.size()), static_cast<ssize_t>(keys.size())); }
    // Ctrl-D, once the line editor is reading. libedit prints the prompt before it leaves cooked mode,
    // and until then the terminal turns Ctrl-D into a NUL byte that does not end the session (a person
    // presses it again; see handoff/api.md).
    void sendEndOfInput() {
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        termios mode{};
        while (tcgetattr(fd_, &mode) == 0 && (mode.c_lflag & ICANON) != 0 && std::chrono::steady_clock::now() < end) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        send("\x04");
    }
    // Waits for the shell to end, for a limited time: a shell that does not end is a failure, not a test
    // that never returns. -1 unless it exited by itself.
    int exitStatus() {
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        int status = 0;
        pid_t done = 0;
        while ((done = waitpid(pid_, &status, WNOHANG)) == 0 && std::chrono::steady_clock::now() < end) {
            pollfd p{fd_, POLLIN, 0};
            char buf[4096];
            if (poll(&p, 1, 50) > 0) {
                const ssize_t n = read(fd_, buf, sizeof(buf));
                if (n > 0) {
                    output_.append(buf, static_cast<size_t>(n));
                }
            }
        }
        if (done == 0) {
            ADD_FAILURE() << "the shell did not end\n" << output_;
            kill(pid_, SIGKILL);
            waitpid(pid_, &status, 0);
            status = -1;
        }
        pid_ = -1;
        close(fd_);
        return status != -1 && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    }
    const std::string& output() const { return output_; }

private:
    pid_t pid_ = -1;
    int fd_ = -1;
    std::string output_;
    size_t scanned_ = 0;
};

TEST(InteractiveShellTest, PromptsEditingAndHistory) {
    // Per process: the checkouts of other agents run this test at the same time.
    const std::string history = ::testing::TempDir() + "creekdb_interactive_history_" + std::to_string(getpid());
    std::remove(history.c_str());
    {
        Terminal t(history);
        ASSERT_TRUE(t.started());
        ASSERT_TRUE(t.waitFor("creekdb> ")) << t.output();
        // A statement over two lines: the second prompt is the continuation prompt.
        t.send("RETURN 1 +\r");
        ASSERT_TRUE(t.waitFor(" ...> ")) << t.output();
        t.send("  2 AS three;\r");
        ASSERT_TRUE(t.waitFor("(1 row, 1 column)")) << t.output();
        ASSERT_TRUE(t.waitFor("Compiled in ")) << t.output();
        ASSERT_TRUE(t.waitFor("creekdb> ")) << t.output();
        // Ctrl-C drops the line being typed.
        t.send("RETURN 4");
        t.send("\x03");
        ASSERT_TRUE(t.waitFor("^C")) << t.output();
        ASSERT_TRUE(t.waitFor("creekdb> ")) << t.output();
        t.send("RETURN 5 AS five;\r");
        ASSERT_TRUE(t.waitFor("five")) << t.output();
        ASSERT_TRUE(t.waitFor("creekdb> ")) << t.output();
        // Up arrow recalls the last statement.
        t.send("\x1b[A\r");
        ASSERT_TRUE(t.waitFor("five")) << t.output();
        ASSERT_TRUE(t.waitFor("creekdb> ")) << t.output();
        t.send("RETURN nope;\r");
        ASSERT_TRUE(t.waitFor("Variable nope is not in scope")) << t.output();
        ASSERT_TRUE(t.waitFor("creekdb> ")) << t.output();
        t.send(":quit\r");
        EXPECT_EQ(t.exitStatus(), 0);
        EXPECT_EQ(t.output().find("RETURN 4;"), std::string::npos);
    }
    std::ifstream in(history);
    std::stringstream content;
    content << in.rdbuf();
    // libedit encodes spaces as \040.
    EXPECT_NE(content.str().find("RETURN\\0401\\040+\\040\\040\\0402\\040AS\\040three;"), std::string::npos)
        << content.str();
    EXPECT_NE(content.str().find(":quit"), std::string::npos) << content.str();
    // The history is read back by the next session.
    {
        Terminal t(history);
        ASSERT_TRUE(t.waitFor("creekdb> ")) << t.output();
        t.send("\x1b[A\x1b[A\r"); // two entries back, before :quit, is RETURN nope;
        ASSERT_TRUE(t.waitFor("Variable nope is not in scope")) << t.output();
        ASSERT_TRUE(t.waitFor("creekdb> ")) << t.output();
        t.sendEndOfInput(); // Ctrl-D ends the session
        EXPECT_EQ(t.exitStatus(), 0);
    }
    std::remove(history.c_str());
}

// Ctrl-C right after the prompt appears, before the shell is reading again: it used to be lost, with
// the shell waiting for a key and no prompt on the screen. Many times, because the window is short.
TEST(InteractiveShellTest, CtrlCRightAfterThePrompt) {
    Terminal t("");
    ASSERT_TRUE(t.started());
    for (int i = 0; i < 300; i++) {
        ASSERT_TRUE(t.waitFor("creekdb> ", 10000)) << "Ctrl-C number " << i << " was lost";
        t.send("\x03");
    }
    ASSERT_TRUE(t.waitFor("creekdb> ", 10000)) << "the last Ctrl-C was lost";
    t.send("RETURN 9 AS still_here;\r");
    ASSERT_TRUE(t.waitFor("still_here")) << t.output();
    ASSERT_TRUE(t.waitFor("creekdb> ")) << t.output();
    t.send(":quit\r");
    EXPECT_EQ(t.exitStatus(), 0);
}

// Keys that edit the line being typed, in a terminal.
TEST(InteractiveShellTest, LineEditing) {
    Terminal t("");
    ASSERT_TRUE(t.started());
    ASSERT_TRUE(t.waitFor("creekdb> ")) << t.output();
    // Left arrows, then a character goes in the middle of the line.
    std::string keys = "RETURN 12 AS left_arrow;";
    for (size_t i = 0; i < std::string("2 AS left_arrow;").size(); i++) {
        keys += "\x1b[D";
    }
    t.send(keys + "3\r");
    ASSERT_TRUE(t.waitFor("left_arrow")) << t.output();
    ASSERT_TRUE(t.waitFor("132")) << t.output();
    ASSERT_TRUE(t.waitFor("creekdb> ")) << t.output();
    // Backspace.
    t.send("RETURN 778\x7f AS back_space;\r");
    ASSERT_TRUE(t.waitFor("back_space")) << t.output();
    ASSERT_TRUE(t.waitFor("77")) << t.output();
    ASSERT_TRUE(t.waitFor("creekdb> ")) << t.output();
    // Ctrl-A goes to the start of the line, Ctrl-E to the end.
    t.send("ETURN 5\x01R\x05 AS start_end;\r");
    ASSERT_TRUE(t.waitFor("start_end")) << t.output();
    ASSERT_TRUE(t.waitFor("creekdb> ")) << t.output();
    // Ctrl-U drops what was typed, the line goes on.
    t.send("garbage\x15RETURN 6 AS kill_line;\r");
    ASSERT_TRUE(t.waitFor("kill_line")) << t.output();
    ASSERT_TRUE(t.waitFor("creekdb> ")) << t.output();
    t.sendEndOfInput();
    EXPECT_EQ(t.exitStatus(), 0);
    EXPECT_EQ(t.output().find("error"), std::string::npos) << t.output();
}

// A semicolon in a string or a comment does not end a statement; a command is one line.
TEST(InteractiveShellTest, MultiLineStatementsAndCommands) {
    Terminal t("");
    ASSERT_TRUE(t.started());
    ASSERT_TRUE(t.waitFor("creekdb> ")) << t.output();
    t.send("RETURN 'a;b'\r");
    ASSERT_TRUE(t.waitFor(" ...> ")) << t.output();
    t.send("  // a comment; not the end\r");
    ASSERT_TRUE(t.waitFor(" ...> ")) << t.output();
    t.send("  AS s, 'c\r");
    ASSERT_TRUE(t.waitFor(" ...> ")) << t.output();
    t.send("d;' AS two_lines;\r");
    ASSERT_TRUE(t.waitFor("a;b")) << t.output();
    ASSERT_TRUE(t.waitFor("creekdb> ")) << t.output();
    // Two statements on one line.
    t.send("RETURN 1 AS first_one; RETURN 2 AS second_one;\r");
    ASSERT_TRUE(t.waitFor("first_one")) << t.output();
    ASSERT_TRUE(t.waitFor("second_one")) << t.output();
    ASSERT_TRUE(t.waitFor("creekdb> ")) << t.output();
    // Commands.
    t.send(":help\r");
    ASSERT_TRUE(t.waitFor(":schema")) << t.output();
    ASSERT_TRUE(t.waitFor("creekdb> ")) << t.output();
    t.send(":mode csv\r");
    ASSERT_TRUE(t.waitFor("creekdb> ")) << t.output();
    t.send(":timer off\r");
    ASSERT_TRUE(t.waitFor("Timer off")) << t.output();
    ASSERT_TRUE(t.waitFor("creekdb> ")) << t.output();
    t.send("UNWIND [1, 2] AS x RETURN x AS in_csv;\r");
    ASSERT_TRUE(t.waitFor("in_csv\r\n1\r\n2\r\n")) << t.output();
    ASSERT_TRUE(t.waitFor("creekdb> ")) << t.output();
    t.send(":nonsense\r");
    ASSERT_TRUE(t.waitFor("Unknown command")) << t.output();
    ASSERT_TRUE(t.waitFor("creekdb> ")) << t.output();
    t.send(":quit\r");
    EXPECT_EQ(t.exitStatus(), 0);
}

// Ctrl-C stops the running query, not the shell.
TEST(InteractiveShellTest, InterruptARunningQuery) {
    Terminal t("");
    ASSERT_TRUE(t.started());
    ASSERT_TRUE(t.waitFor("creekdb> ")) << t.output();
    t.send("UNWIND range(1, 5000) AS a UNWIND range(1, 5000) AS b UNWIND range(1, 5000) AS c RETURN count(*);\r");
    // Long enough for the query to have started.
    std::this_thread::sleep_for(std::chrono::milliseconds(1000));
    t.send("\x03");
    ASSERT_TRUE(t.waitFor("interrupted")) << t.output();
    ASSERT_TRUE(t.waitFor("creekdb> ")) << t.output();
    t.send("RETURN 8 AS still_here;\r");
    ASSERT_TRUE(t.waitFor("still_here")) << t.output();
    ASSERT_TRUE(t.waitFor("creekdb> ")) << t.output();
    t.send(":quit\r");
    EXPECT_EQ(t.exitStatus(), 0);
}

// ---- The binary in scripts

struct ShellRun {
    int status = -1;
    std::string out, err;
};

class ShellBinaryTest : public ::testing::Test {
protected:
    void SetUp() override {
        dir = std::filesystem::path(::testing::TempDir()) / ("creekdb_shell_binary_" + std::to_string(getpid()));
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
    }
    void TearDown() override { std::filesystem::remove_all(dir); }

    // `arguments` (a shell command line after the program), with `input` on stdin.
    ShellRun run(const std::string& arguments, const std::string& input = "") {
        const auto errFile = (dir / "stderr").string();
        const auto inFile = (dir / "stdin").string();
        std::ofstream(inFile) << input;
        const std::string command = std::string(CREEKDB_SHELL_PATH) + " --gpu-memory 1GiB " + arguments + " < " + inFile + " 2> " + errFile;
        ShellRun result;
        std::unique_ptr<FILE, int (*)(FILE*)> pipe(popen(command.c_str(), "r"), pclose);
        std::array<char, 4096> buffer;
        while (pipe) {
            const size_t n = fread(buffer.data(), 1, buffer.size(), pipe.get());
            if (n == 0) {
                break;
            }
            result.out.append(buffer.data(), n);
        }
        const int status = pclose(pipe.release());
        result.status = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
        std::ifstream err(errFile);
        std::stringstream text;
        text << err.rdbuf();
        result.err = text.str();
        return result;
    }
    std::string file(const std::string& name, const std::string& content) {
        const auto path = (dir / name).string();
        std::ofstream(path) << content;
        return path;
    }

    std::filesystem::path dir;
};

TEST_F(ShellBinaryTest, CommandOption) {
    auto r = run("--mode csv -c 'UNWIND [1, 2] AS x RETURN x * 10 AS y'");
    EXPECT_EQ(r.status, 0) << r.err;
    EXPECT_EQ(r.out, "y\n10\n20\n");
    EXPECT_EQ(r.err, "");
    // Several, in order, in one session.
    r = run("--mode csv -c 'CREATE NODE TABLE T(id INT64 PRIMARY KEY); CREATE (:T {id: 7})' -c 'MATCH (t:T) RETURN t.id AS id'");
    EXPECT_EQ(r.status, 0) << r.err;
    EXPECT_NE(r.out.find("id\n7\n"), std::string::npos) << r.out;
    // A failure sets the exit status; the error goes to stderr.
    r = run("--mode csv -c 'RETURN nope' -c 'RETURN 1 AS after'");
    EXPECT_EQ(r.status, 1);
    EXPECT_NE(r.err.find("nope"), std::string::npos) << r.err;
    EXPECT_NE(r.out.find("after\n1\n"), std::string::npos) << r.out;
}

TEST_F(ShellBinaryTest, FileOption) {
    const auto script = file("script.cypher",
        "// A script: comments, statements over several lines, a command.\n"
        "CREATE NODE TABLE T(id INT64 PRIMARY KEY, s STRING);\n"
        "CREATE (:T {id: 1,\n"
        "            s: 'a;b'});\n"
        ":mode tsv\n"
        "MATCH (t:T)\n"
        "RETURN t.id AS id, t.s AS s\n");
    auto r = run("-f " + script);
    EXPECT_EQ(r.status, 0) << r.err;
    EXPECT_NE(r.out.find("id\ts\n1\ta;b\n"), std::string::npos) << r.out;

    // With a database, -f and -c run in that order; the next process sees the data.
    const auto database = (dir / "db").string();
    r = run(database + " --mode csv -f " + script + " -c 'MATCH (t:T) RETURN count(*) AS n'");
    EXPECT_EQ(r.status, 0) << r.err;
    r = run(database + " --read-only --mode csv -c 'MATCH (t:T) RETURN t.s AS s'");
    EXPECT_EQ(r.status, 0) << r.err;
    EXPECT_EQ(r.out, "s\na;b\n");
    r = run(database + " --read-only -c 'CREATE (:T {id: 2})'");
    EXPECT_EQ(r.status, 1);
    EXPECT_NE(r.err.find("read-only"), std::string::npos) << r.err;

    r = run("-f " + (dir / "missing.cypher").string());
    EXPECT_EQ(r.status, 1);
    EXPECT_NE(r.err.find("missing.cypher"), std::string::npos) << r.err;
}

TEST_F(ShellBinaryTest, StandardInput) {
    auto r = run("--mode csv", "CREATE NODE TABLE T(id INT64 PRIMARY KEY);\nCREATE (:T {id: 7});\nMATCH (t:T)\nRETURN t.id AS id;\n");
    EXPECT_EQ(r.status, 0) << r.err;
    EXPECT_NE(r.out.find("id\n7\n"), std::string::npos) << r.out;
    // No prompts and no banner when the input is not a terminal.
    EXPECT_EQ(r.out.find("creekdb>"), std::string::npos) << r.out;
    EXPECT_EQ(r.out.find(":help"), std::string::npos) << r.out;
    r = run("--mode csv", "RETURN nope;\nRETURN 1 AS after;\n");
    EXPECT_EQ(r.status, 1);
    EXPECT_NE(r.out.find("after\n1\n"), std::string::npos) << r.out;
    r = run("--mode csv", ":quit\nRETURN 1 AS never;\n");
    EXPECT_EQ(r.status, 0) << r.err;
    EXPECT_EQ(r.out, "");
}

TEST_F(ShellBinaryTest, OutputFormats) {
    const std::string query = "-c \"UNWIND [1, 2] AS x RETURN x AS id, 'a,b' AS s, CASE WHEN x = 2 THEN NULL ELSE 0.5 END AS d\"";
    auto r = run("--mode csv " + query);
    EXPECT_EQ(r.status, 0) << r.err;
    EXPECT_EQ(r.out, "id,s,d\n1,\"a,b\",0.5\n2,\"a,b\",\n");
    r = run("--mode tsv " + query);
    EXPECT_EQ(r.out, "id\ts\td\n1\ta,b\t0.5\n2\ta,b\t\n");
    r = run("--mode jsonl " + query);
    EXPECT_EQ(r.out, "{\"id\": 1, \"s\": \"a,b\", \"d\": 0.5}\n{\"id\": 2, \"s\": \"a,b\", \"d\": null}\n");
    r = run("--mode json " + query);
    EXPECT_NE(r.out.find("\"id\": 1"), std::string::npos) << r.out;
    EXPECT_NE(r.out.find("\"d\": null"), std::string::npos) << r.out;
    EXPECT_EQ(r.out.front(), '[');
    r = run("--mode markdown " + query);
    EXPECT_NE(r.out.find("| id"), std::string::npos) << r.out;
    EXPECT_NE(r.out.find("| ---"), std::string::npos) << r.out;
    EXPECT_NE(r.out.find("a,b"), std::string::npos) << r.out;
    r = run(query); // box by default
    EXPECT_NE(r.out.find("\xe2\x94\x82"), std::string::npos) << r.out;
    EXPECT_NE(r.out.find("(2 rows, 3 columns)"), std::string::npos) << r.out;
    r = run("--mode nonsense -c 'RETURN 1'");
    EXPECT_EQ(r.status, 2);
    EXPECT_NE(r.err.find("nonsense"), std::string::npos) << r.err;
}

TEST_F(ShellBinaryTest, VersionAndHelp) {
    auto r = run("--version");
    EXPECT_EQ(r.status, 0);
    EXPECT_EQ(r.out, std::string("creekdb ") + CREEKDB_VERSION + "\n");
    r = run("--help");
    EXPECT_EQ(r.status, 0);
    EXPECT_NE(r.out.find("--command"), std::string::npos);
    EXPECT_NE(r.out.find("--file"), std::string::npos);
}

} // namespace
