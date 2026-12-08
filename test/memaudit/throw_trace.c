/* memaudit: prints the stack of exceptions thrown on a thread that asked for it (ctxloss_probe --trace-throws).
   In C so that it does not clash with the C++ declaration of __cxa_throw. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <execinfo.h>
#include <unistd.h>

__thread int memaudit_trace_throws = 0;
volatile int memaudit_loss_injected = 0;

void __cxa_throw(void* thrown, void* type, void (*destructor)(void*)) {
    static void (*real)(void*, void*, void (*)(void*)) = 0;
    if (!real) {
        real = (void (*)(void*, void*, void (*)(void*)))dlsym(RTLD_NEXT, "__cxa_throw");
    }
    if (memaudit_trace_throws > 0 && memaudit_loss_injected) {
        void* frames[40];
        int n = backtrace(frames, 40);
        static const char header[] = "--- throw ---\n";
        memaudit_trace_throws--;
        (void)!write(2, header, sizeof(header) - 1);
        backtrace_symbols_fd(frames, n, 2);
    }
    real(thrown, type, destructor);
    __builtin_unreachable();
}
