// MIT License, see LICENSE
//
// ftlc-bridge: `__import("window.mm")` in an FTLC program.
//
// The imported file is compiled by Apple clang into a dylib. Every function in
// it marked BRIDGE gets a trampoline on the clang side and a typed inline
// wrapper on the FTLC side. Numbers and pointers that fit in registers are passed
// directly. For other signatures the two sides share only one packed argument
// block whose layout both compute from the same template (see `shared`), so
// FTLC's limits on imported parameters do not apply.

#include "plugin/plugin.h"
#include "support/track.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace Ftl::Plugins::Bridge {

using namespace Ftl::Plugin;

constexpr const char* version = "4";

// Compiled by both FTLC and clang: it defines the argument block.
constexpr const char* shared = R"cc(
namespace ftlc_bridge {
template <class T> inline constexpr bool by_value = __is_trivially_copyable(T) && __is_standard_layout(T);
template <class... T> struct pack {};
template <class T, class... U> struct pack<T, U...> { T head; [[no_unique_address]] pack<U...> tail; };
template <class R> struct slot { R value; };
template <> struct slot<void> {};
template <class R, class... A> struct block {
    unsigned long size;
    pack<A...> args;
    slot<R> result;
};
}
)cc";

constexpr const char* clang_side = R"cc(
#include <cstdio>
#include <cstdlib>
namespace ftlc_bridge {
template <class R, class... A, class... V>
void run(R (*f)(A...), block<R, A...>& b, pack<>&, V&... v) {
    if constexpr (__is_same(R, void)) f(v...);
    else ::new (&b.result.value) R(f(v...));
}
template <class R, class... A, class T, class... U, class... V>
void run(R (*f)(A...), block<R, A...>& b, pack<T, U...>& p, V&... v) { run(f, b, p.tail, v..., p.head); }
template <class T> struct target { using type = T; };
template <class T> struct target<T*> : target<T> {};
template <class Tag, int I, class T> struct arg { T value; };
template <class Tag, int I> struct arg<Tag, I, void> {};
template <class T> constexpr auto size_of(int) -> decltype(sizeof(T)) { return sizeof(T); }
template <class T> constexpr unsigned long size_of(...) { return 0; }  // incomplete, or an Objective-C object
template <class Tag, int I, class... T> struct layouts { static constexpr unsigned long size = 0; };
template <class Tag, int I, class T, class... U> struct layouts<Tag, I, T, U...> {
    static constexpr unsigned long size = sizeof(arg<Tag, I, T>) + size_of<typename target<T>::type>(0) + layouts<Tag, I + 1, U...>::size;
};
// How a direct call passes a T: all integers with 64 bits, so that the compilers need not agree on who extends them.
template <class T> inline constexpr bool whole = __is_enum(T) || (__is_integral(T) && sizeof(T) <= 8);
template <class T> inline constexpr bool real = __is_same(T, float) || __is_same(T, double);
template <class T> inline constexpr bool address = __is_pointer(T);
template <bool Same, bool Address, class T> struct pass { using type = long; };
template <class T> struct pass<true, false, T> { using type = T; };
template <class T> struct pass<false, true, T> { using type = void*; };
template <class T> using pass_t = typename pass<real<T> || __is_same(T, void), address<T>, T>::type;
template <int I, class... T> struct nth;
template <class T, class... U> struct nth<0, T, U...> { using type = pass_t<T>; };
template <int I, class T, class... U> struct nth<I, T, U...> : nth<I - 1, U...> {};
template <int I, class F> struct part;
template <int I, class R, class... A> struct part<I, R (*)(A...)> : nth<I, R, A...> {};
template <int I, class R, class... A> struct part<I, R (*)(A...) noexcept> : nth<I, R, A...> {};
template <class T> T unpass(pass_t<T> v) {
    if constexpr (address<T>) return __builtin_bit_cast(T, v);
    else return static_cast<T>(v);
}
template <class R, class... A> pass_t<R> ftlc_bridge_direct(R (*f)(A...), pass_t<A>... v) {
    if constexpr (!((whole<A> || real<A> || address<A>) && ...)) __builtin_trap();  // never imported
    else if constexpr (__is_same(R, void)) f(unpass<A>(v)...);
    else if constexpr (address<R>) return __builtin_bit_cast(void*, f(unpass<A>(v)...));
    else if constexpr (whole<R> || real<R>) return static_cast<pass_t<R>>(f(unpass<A>(v)...));
    else __builtin_trap();
}
template <class T> inline constexpr bool ok = by_value<T>;
template <> inline constexpr bool ok<void> = true;
template <class Tag, class R, class... A> void ftlc_bridge_enter(R (*f)(A...), void* p, const char* name) {
    static_assert(ok<R> && (ok<A> && ...),
                  "a BRIDGE function passes numbers, pointers and plain structs only");
    static_assert(layouts<Tag, 0, R, A...>::size + 1 != 0);
    auto& b = *static_cast<block<R, A...>*>(p);
    if (b.size != sizeof b) {
        std::fprintf(stderr, "ftlc-bridge: '%s': the two compilers lay out its arguments differently\n", name);
        std::abort();
    }
    run(f, b, b.args);
}
}
)cc";

constexpr const char* ftlc_side = R"cc(
namespace ftlc_bridge {
template <class R, class... A> void* wire(R (*f)(A...)) { return f ? (void*)__builtin_ftl_callback(f) : nullptr; }
template <class R, class... A> void* wire(R (*f)(A...) noexcept) { return f ? (void*)__builtin_ftl_callback(f) : nullptr; }
template <class T> T wire(T v) { return v; }
template <class T> struct bare { using type = T; };
template <class T> struct bare<const T> : bare<T> {};
template <class T> struct bare<volatile T> : bare<T> {};
template <class T> struct bare<const volatile T> : bare<T> {};
template <class T> struct bare<T&> : bare<T> {};
template <class T> struct target : bare<T> {};
template <class T> struct target<T*> : target<typename bare<T>::type> {};
template <class T> struct target<T* const> : target<typename bare<T>::type> {};
template <class T> inline constexpr bool pointer = false;
template <class T> inline constexpr bool pointer<T*> = true;
// 'i', 'u', 'f', 'b' and 'p': a signed or unsigned integer, a floating-point number, a bool, a pointer, as clang has it.
template <class T, char Kind, unsigned long Size> consteval bool like() {
    using U = typename bare<T>::type;
    if constexpr (sizeof(U) != Size || __is_class(U) || __is_union(U)) return false;
    else if constexpr (__is_enum(U)) return Kind == 'i' || Kind == 'u';
    else if constexpr (pointer<U>) return Kind == 'p';
    else if constexpr (!requires { U(0.5); }) return false;
    else if constexpr (__is_same(U, bool)) return Kind == 'b';
    else if constexpr (U(0.5) != U(0)) return Kind == 'f';
    else return Kind == (U(-1) < U(0) ? 'i' : 'u');
}
template <class... None> requires (sizeof...(None) == 0) pack<> make() { return {}; }
template <class T, class... U> pack<T, U...> make(T v, U... u) { return {v, make(u...)}; }
}
)cc";

// ---- reading the source ----------------------------------------------------

bool word(char c) { return c == '_' || (c >= '0' && c <= '9') || ((c | 32) >= 'a' && (c | 32) <= 'z'); }
bool space(char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }

StringView trim(StringView s) {
    while (!s.empty() && space(s[0])) s = s.substr(1);
    while (!s.empty() && space(s[s.size() - 1])) s = s.substr(0, s.size() - 1);
    return s;
}

// A copy of the source, same length, with comments, literals and directives blanked.
String blank(StringView s) {
    String o(s);
    auto wipe = [&](usize a, usize b) {
        for (; a < b; ++a)
            if (o[a] != '\n') o[a] = ' ';
    };
    bool line_start = true;
    for (usize i = 0; i < s.size();) {
        usize e = i;
        if (s.substr(i, 2) == "//") {
            while (e < s.size() && s[e] != '\n') ++e;
        } else if (s.substr(i, 2) == "/*") {
            usize close = s.find("*/", i + 2);
            e = close == StringView::npos ? s.size() : close + 2;
        } else if (line_start && s[i] == '#') {
            while (e < s.size() && s[e] != '\n') e += s[e] == '\\' && e + 1 < s.size() ? 2 : 1;
            e = min(e, s.size());
        } else if (s[i] == 'R' && i + 1 < s.size() && s[i + 1] == '"' && (i == 0 || !word(s[i - 1]))) {
            usize open = s.find("(", i);
            if (open == StringView::npos) break;
            String close = ")" + String(s.substr(i + 2, open - i - 2)) + "\"";
            usize at = s.find(close, open);
            e = at == StringView::npos ? s.size() : at + close.size();
        } else if (s[i] == '"' || (s[i] == '\'' && (i == 0 || !word(s[i - 1])))) {
            for (e = i + 1; e < s.size() && s[e] != s[i] && s[e] != '\n';) e += s[e] == '\\' ? 2 : 1;
            e = min(e + 1, s.size());
        } else {
            if (s[i] == '\n') line_start = true;
            else if (!space(s[i])) line_start = false;
            ++i;
            continue;
        }
        wipe(i, e), i = e;
    }
    return o;
}

struct Fn {
    String result, params, args, name;
    u32 at;
};

// The last identifier of a parameter, or the one inside `(*name)`.
StringView param_name(StringView p) {
    if (usize f = p.find("(*"); f != StringView::npos) {
        usize b = f + 2;
        while (b < p.size() && space(p[b])) ++b;
        usize e = b;
        while (e < p.size() && word(p[e])) ++e;
        return p.substr(b, e - b);
    }
    if (usize b = p.find("["); b != StringView::npos) p = trim(p.substr(0, b));
    usize b = p.size();
    while (b > 0 && word(p[b - 1])) --b;
    StringView name = p.substr(b);
    if (trim(p.substr(0, b)).empty()) return {};
    for (StringView type : {"int", "long", "short", "char", "bool", "float", "double", "unsigned", "signed", "const", "void"})
        if (name == type) return {};
    return name;
}

bool read_function(const FileIn& in, StringView code, usize at, Vec<Fn>& fns) {
    usize b = at + 6, e = b;
    int depth = 0;
    usize open = 0, close = 0;
    for (; e < code.size(); ++e) {
        char c = code[e];
        if (c == '(' && depth++ == 0 && !open) open = e;
        if (c == ')' && --depth == 0 && !close) close = e;
        if (depth == 0 && (c == '{' || c == ';')) break;
    }
    auto bad = [&](StringView why) { return in.error(u32(at), why, 6), false; };
    if (e == code.size() || !open || !close) return bad("BRIDGE goes before a function: 'BRIDGE int area(int w, int h) { ... }'");
    if (code[e] == ';') return bad("BRIDGE goes on the function's definition, not on a declaration");
    if (StringView tail = trim(code.substr(close + 1, e - close - 1)); !tail.empty() && tail != "noexcept")
        return bad("a BRIDGE function has the form 'BRIDGE result name(parameters) { ... }'");
    StringView head = trim(code.substr(b, open - b));
    usize n = head.size();
    while (n > 0 && word(head[n - 1])) --n;
    Fn f{String(trim(head.substr(0, n))), {}, {}, String(head.substr(n)), u32(at)};
    if (f.name.empty() || f.result.empty()) return bad("a BRIDGE function has the form 'BRIDGE result name(parameters) { ... }'");
    for (StringView w : {"static ", "inline ", "extern ", "template"})
        if (f.result.starts_with(w) || f.result == trim(w)) return bad("a BRIDGE function cannot be static, inline, extern or a template");
    for (const Fn& o : fns)
        if (o.name == f.name) return bad("two BRIDGE functions have the name '" + f.name + "': overloads cannot cross");
    StringView all = trim(code.substr(open + 1, close - open - 1));
    String whole = f.result + " " + String(all);
    if (whole.find("std::") != String::npos)
        return bad("a BRIDGE signature cannot use std:: types: FTLC's library lays them out differently "
                   "(pass a pointer and a length)");
    if (whole.find("&") != String::npos) return bad("a BRIDGE function cannot take or return a reference: pass a pointer");
    if (all.find("...") != StringView::npos) return bad("a BRIDGE function cannot be variadic");
    if (all.find("=") != StringView::npos) return bad("a BRIDGE function cannot have default arguments");
    if (all == "void") all = {};
    f.params = String(all);
    for (usize i = 0, from = 0, d = 0; !all.empty() && i <= all.size(); ++i) {
        char c = i < all.size() ? all[i] : ',';
        if (c == '(' || c == '[' || c == '<') ++d;
        if (c == ')' || c == ']' || c == '>') --d;
        if (c != ',' || (d && i < all.size())) continue;
        StringView name = param_name(trim(all.substr(from, i - from)));
        if (name.empty()) return bad("every parameter of a BRIDGE function needs a name");
        if (!f.args.empty()) f.args += ", ";
        f.args += String(name);
        from = i + 1;
    }
    fns.push_back(f);
    return true;
}

bool read_functions(const FileIn& in, StringView code, Vec<Fn>& fns) {
    int depth = 0;
    for (usize i = 0; i < code.size(); ++i) {
        if (code[i] == '{') ++depth;
        if (code[i] == '}') --depth;
        if (code.substr(i, 6) != "BRIDGE" || (i && word(code[i - 1])) || (i + 6 < code.size() && word(code[i + 6]))) continue;
        if (depth) return in.error(u32(i), "a BRIDGE function must be at file scope, outside namespaces and extern \"C\" blocks", 6), false;
        if (!read_function(in, code, i, fns)) return false;
    }
    if (fns.empty()) return in.error(0, "nothing to import: mark functions with BRIDGE"), false;
    return true;
}

// ---- running clang -----------------------------------------------------------

// No shell: arguments reach the program as they are. Output goes to `log`.
int run(const Vec<String>& args, const String& cwd, String& output, const String& out_file = {}) {
    int fds[2];
    if (pipe(fds)) return 127;
    fcntl(fds[0], F_SETFD, FD_CLOEXEC);
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    if (out_file.empty()) posix_spawn_file_actions_adddup2(&fa, fds[1], 1);
    else posix_spawn_file_actions_addopen(&fa, 1, out_file.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    posix_spawn_file_actions_adddup2(&fa, fds[1], 2);
    posix_spawn_file_actions_addclose(&fa, fds[1]);
    if (!cwd.empty()) posix_spawn_file_actions_addchdir_np(&fa, cwd.c_str());
    Vec<char*> argv;
    for (const String& a : args) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    pid_t pid = 0;
    int failed = posix_spawnp(&pid, argv[0], &fa, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&fa);
    close(fds[1]);
    char buf[4096];
    for (ssize_t n; !failed && ((n = read(fds[0], buf, sizeof buf)) > 0 || (n < 0 && errno == EINTR));)
        if (n > 0) output.append(buf, usize(n));
    close(fds[0]);
    if (failed) return output = std::strerror(failed), 127;
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128;
}

Vec<String> split(StringView s) {
    Vec<String> v;
    for (usize i = 0; i < s.size();) {
        while (i < s.size() && space(s[i])) ++i;
        usize b = i;
        while (i < s.size() && !space(s[i])) ++i;
        if (i > b) v.push_back(String(s.substr(b, i - b)));
    }
    return v;
}

// A source file may choose what it is built against, not make the compiler run
// something: -fplugin, -Xclang, -B, response files and the like are refused.
bool flag_allowed(StringView f) {
    for (StringView exact : {"-fobjc-arc", "-fno-objc-arc", "-fexceptions", "-fno-exceptions", "-frtti", "-fno-rtti",
                             "-g", "-pthread", "-ObjC", "-fmodules", "-funwind-tables", "-stdlib=libc++"})
        if (f == exact) return true;
    for (StringView start : {"-std=", "-O", "-I", "-D", "-U", "-L", "-l", "-F", "-mmacosx-version-min=", "-Wl,-search_paths_first",
                             "-Wl,-headerpad_max_install_names"})
        if (f.starts_with(start) && f.size() > (start == "-O" ? 1 : start.size() - (start.starts_with("-Wl") ? 1 : 0))) return true;
    return f.starts_with("-W") && f.find(",") == StringView::npos;
}

bool add_flags(const FileIn& in, u32 at, const Vec<String>& flags, Vec<String>& to) {
    for (usize i = 0; i < flags.size(); ++i) {
        if (flags[i] == "-framework" || flags[i] == "-isystem") {
            if (i + 1 == flags.size() || flags[i + 1].starts_with("-"))
                return in.error(at, "'" + flags[i] + "' needs a name"), false;
            to.push_back(flags[i]), to.push_back(flags[++i]);
        } else if (flag_allowed(flags[i])) {
            to.push_back(flags[i]);
        } else {
            return in.error(at, "'" + flags[i] + "' is not a flag a bridge file may give clang"), false;
        }
    }
    return true;
}

// `// bridge: -framework AppKit` and `// bridge-config: llvm-config --cxxflags --libs core`
bool read_directives(const FileIn& in, const String& dir, Vec<String>& flags) {
    StringView s = in.bytes;
    for (usize i = 0; i < s.size();) {
        usize e = min(s.find("\n", i), s.size());
        StringView line = trim(s.substr(i, e - i));
        u32 at = u32(i);
        i = e + 1;
        if (line.starts_with("// bridge:")) {
            if (!add_flags(in, at, split(line.substr(10)), flags)) return false;
        } else if (line.starts_with("// bridge-config:")) {
            Vec<String> cmd = split(line.substr(17));
            if (cmd.empty() || !(cmd[0].ends_with("-config")) || cmd[0].find("/") != String::npos)
                return in.error(at, "bridge-config runs a program on the PATH whose name ends in -config "
                                    "(llvm-config, pkg-config)"), false;
            for (usize k = 1; k < cmd.size(); ++k)
                if (cmd[k].starts_with("-") && cmd[k] != "--cxxflags" && cmd[k] != "--cflags" && cmd[k] != "--ldflags"
                    && cmd[k] != "--libs" && cmd[k] != "--system-libs" && cmd[k] != "--link-shared" && cmd[k] != "--link-static")
                    return in.error(at, "bridge-config does not pass on '" + cmd[k] + "'"), false;
            String output;
            if (int code = run(cmd, dir, output)) 
                return in.error(at, "'" + cmd[0] + "' failed (" + String(std::to_string(code)) + "): " + String(trim(output))), false;
            if (!add_flags(in, at, split(output), flags)) return false;
        }
    }
    return true;
}

// ---- files and the cache -----------------------------------------------------

String env(const char* name) {
    const char* v = std::getenv(name);
    return v ? String(v) : String();
}

bool make_dirs(const String& path) {
    for (usize i = 1; i <= path.size(); ++i)
        if (i == path.size() || path[i] == '/')
            if (mkdir(path.substr(0, i).c_str(), 0755) && errno != EEXIST) return false;
    return true;
}

bool read_file(const String& path, String& to) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char buf[8192];
    for (usize n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) to.append(buf, n);
    bool ok = !std::ferror(f);
    std::fclose(f);
    return ok;
}

bool write_file(const String& path, StringView bytes) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    return std::fclose(f) == 0 && ok;
}

String hash(StringView s) {
    u64 a = 0xcbf29ce484222325, b = 0x9e3779b97f4a7c15;
    for (char c : s) a = (a ^ u8(c)) * 0x100000001b3, b = (b ^ u8(c)) * 0xff51afd7ed558ccd, b ^= b >> 29;
    char buf[40];
    std::snprintf(buf, sizeof buf, "%016llx%016llx", static_cast<unsigned long long>(a), static_cast<unsigned long long>(b));
    return buf;
}

// Changes whenever the file does: unlike the modification time, nothing can set the change time back.
String stamp(const String& path) {
    struct stat st;
    if (stat(path.c_str(), &st)) return {};
    char buf[120];
    std::snprintf(buf, sizeof buf, "%llu:%lld:%lld.%09ld:%lld.%09ld", static_cast<unsigned long long>(st.st_ino),
                  static_cast<long long>(st.st_size), static_cast<long long>(st.st_mtim.tv_sec), static_cast<long>(st.st_mtim.tv_nsec),
                  static_cast<long long>(st.st_ctim.tv_sec), static_cast<long>(st.st_ctim.tv_nsec));
    return buf;
}

// The headers clang read, as `stamp hash path` lines with the first two still empty.
String headers_of(const String& depfile, const String& dir, const String& glue) {
    String text, out, path;
    if (!read_file(depfile, text)) return {};
    usize i = text.find(": ");
    if (i == String::npos) return {};
    auto flush = [&] {
        if (path == glue) path = String();  // deleted after the build; the key covers it
        if (path.empty()) return;
        if (path[0] != '/') path = dir + "/" + path;
        out += "- - " + path + "\n", path = String();
    };
    for (i += 2; i < text.size(); ++i) {
        if (text[i] == '\\' && i + 1 < text.size()) {
            if (text[i + 1] == '\n') flush();
            else path += text[i + 1];
            ++i;
        } else if (space(text[i])) flush();
        else path += text[i];
    }
    flush();
    return out;
}

// Brings the lines up to date, reading only files whose stamp changed, and returns a name for what
// the headers contain now. Empty when there is no list or a header is gone.
String contents(String& headers) {
    String out, all;
    for (usize i = 0; i < headers.size();) {
        usize e = min(headers.find("\n", i), headers.size());
        StringView line = StringView(headers).substr(i, e - i);
        i = e + 1;
        usize a = line.find(" "), b = a == StringView::npos ? a : line.find(" ", a + 1);
        if (b == StringView::npos) return {};
        String path(line.substr(b + 1)), now = stamp(path), sum(line.substr(a + 1, b - a - 1)), bytes;
        if (now.empty()) return {};
        if (now != line.substr(0, a)) {
            if (!read_file(path, bytes)) return {};
            sum = hash(bytes);
        }
        out += now + " " + sum + " " + path + "\n", all += sum + " " + path + "\n";
    }
    headers = out;
    return all.empty() ? String() : hash(all);
}

// What selects the compiler and SDK behind /usr/bin/clang++, and where they look for files.
String toolchain(const String& cxx) {
    String s = cxx + " " + stamp(cxx);
    char real[4096];
    if (realpath("/var/db/xcode_select_link", real)) s += String("\n") + real;
    for (const char* name : {"DEVELOPER_DIR", "TOOLCHAINS", "SDKROOT", "MACOSX_DEPLOYMENT_TARGET", "CPATH", "CPLUS_INCLUDE_PATH",
                             "OBJCPLUS_INCLUDE_PATH", "LIBRARY_PATH"})
        s += String("\n") + name + "=" + env(name);
    return s;
}

// ---- comparing structs -------------------------------------------------------

// What clang's -fdump-record-layouts-canonical prints for one struct:
//          0 | struct Line
//          0 |   struct Point from
//          0 |     int x
//     8:0-2 |   unsigned int kind
struct Member {
    String type, name;
    u64 offset = 0;
    int depth = 0;
    bool bits = false;
};
struct Record {
    u64 size = 0;
    Vec<Member> members;
};
using Records = UnorderedMap<String, Record>;

bool number(StringView s, usize& i, u64& n) {
    usize b = i;
    for (n = 0; i < s.size() && s[i] >= '0' && s[i] <= '9'; ++i) n = n * 10 + u64(s[i] - '0');
    return i > b;
}

Records read_records(StringView dump) {
    Records all;
    String title;
    Record now;
    for (usize i = 0; i < dump.size();) {
        usize e = min(dump.find("\n", i), dump.size());
        StringView line = dump.substr(i, e - i);
        i = e + 1;
        usize bar = line.find(" | ");
        if (bar == StringView::npos) continue;
        StringView at = trim(line.substr(0, bar)), text = line.substr(bar + 3);
        if (at.empty()) {
            usize n = text.find("[sizeof=");
            if (n == StringView::npos) continue;
            number(text, n += 8, now.size);
            if (!title.empty()) all[title] = now;
            title = String(), now = {};
            continue;
        }
        Member m;
        usize k = 0;
        if (!number(at, k, m.offset)) continue;
        m.bits = k < at.size();
        while (k = usize(m.depth) * 2, k < text.size() && text[k] == ' ') ++m.depth;
        text = text.substr(k);
        bool base = false;
        for (StringView note : {" (empty)", " (base)", " (primary base)", " (virtual base)"})
            if (text.ends_with(note)) text = text.substr(0, text.size() - note.size()), base = true;
        if (m.depth == 0) {
            title = String(trim(text)), now = {};
            continue;
        }
        usize gap = base ? StringView::npos : text.rfind(" ");
        m.type = String(trim(text.substr(0, gap)));
        if (gap != StringView::npos) m.name = String(text.substr(gap + 1));
        // An unnamed struct is printed as `struct S::(unnamed at file:1:2) `.
        if (m.name.find(")") != String::npos) m.type = String(trim(text)), m.name = String();
        now.members.push_back(m);
    }
    return all;
}

// A scalar as `like` takes it, or an empty string for enums and types it does not know.
String scalar(StringView t) {
    if (t.ends_with("*") || t.find("(*)") != StringView::npos) return "'p', 8";
    struct { const char* name; const char* like; } const known[] = {
        {"_Bool", "'b', 1"}, {"bool", "'b', 1"}, {"char", "'i', 1"}, {"signed char", "'i', 1"}, {"unsigned char", "'u', 1"},
        {"short", "'i', 2"}, {"unsigned short", "'u', 2"}, {"int", "'i', 4"}, {"unsigned int", "'u', 4"}, {"long", "'i', 8"},
        {"unsigned long", "'u', 8"}, {"long long", "'i', 8"}, {"unsigned long long", "'u', 8"}, {"float", "'f', 4"}, {"double", "'f', 8"}};
    for (const auto& k : known)
        if (t == k.name) return k.like;
    return {};
}

StringView unqualified(StringView t) {
    for (bool again = true; again;) {
        again = false;
        t = trim(t);
        for (StringView q : {"const ", "volatile "})
            if (t.starts_with(q)) t = t.substr(q.size()), again = true;
        for (StringView q : {"*const", "*volatile", "*restrict", "*__restrict"})
            if (t.ends_with(q)) t = t.substr(0, t.size() - q.size() + 1), again = true;
    }
    return t;
}

struct Checks {
    const Records& records;
    String prefix, code;
    UnorderedMap<String, String> made;

    void expect(const String& path, const String& test, const String& what) {
        code += "    if constexpr (requires(T& v) { v." + path + "; })\n      static_assert(" + test + ", " + cxx_string(what) + ");\n";
    }
    void members(const Record& r, const String& title, const String& path, u64 base) {
        // Names of the enclosing members by depth; an unnamed struct or a base adds none.
        Vec<String> in{path};
        for (const Member& m : r.members) {
            while (in.size() > usize(m.depth)) in.pop_back();
            String name = m.name;
            StringView type = unqualified(m.type), element = type;
            String first;
            u64 count = 1;
            if (usize b = type.find("["); b != StringView::npos && type.ends_with("]") && !name.empty()) {
                element = unqualified(type.substr(0, b));
                for (usize k = b; k < type.size() && type[k] == '['; ++k) {
                    u64 n = 0;
                    if (!number(type, ++k, n)) break;
                    count *= n, first += "[0]";
                }
            }
            String full = in.back() + name;
            in.push_back(name.empty() ? in.back() : full + ".");
            if (name.empty() || m.bits) continue;
            String shown = "'" + title + "' differs between the two compilers: clang has '" + full + "' ";
            expect(full, "__builtin_offsetof(T, " + full + ") == " + std::to_string(base + m.offset),
                   shown + "at byte " + std::to_string(base + m.offset));
            auto nested = records.find(String(element));
            if (nested != records.end()) {
                expect(full, "sizeof(static_cast<T*>(nullptr)->" + full + ") == " + std::to_string(count * nested->second.size),
                       shown + "with " + std::to_string(count * nested->second.size) + " bytes");
                if (count && !first.empty()) members(nested->second, title, full + first + ".", base + m.offset);
            } else if (String want = scalar(element); !want.empty() && count) {
                String value = "static_cast<T*>(nullptr)->" + full;
                expect(full, "sizeof(" + value + ") == " + std::to_string(count) + " * sizeof(" + value + first
                                 + ") && ftlc_bridge::like<decltype((" + value + first + ")), " + want + ">()",
                       shown + "as '" + (m.type == "_Bool" ? String("bool") : m.type) + "'");
            }
        }
    }
    // The name of a template that checks a type against a struct of clang's.
    String of(const String& title) {
        if (auto it = made.find(title); it != made.end()) return it->second;
        const Record& r = records.find(title)->second;
        String name = prefix + std::to_string(made.size());
        made[title] = name;
        code += "template <class T> consteval bool " + name + "() {\n  if constexpr (requires { sizeof(T); }) {\n";
        members(r, title, {}, 0);
        code += "    static_assert(sizeof(T) == " + std::to_string(r.size) + ", "
            + cxx_string("'" + title + "' has " + std::to_string(r.size) + " bytes in clang and another size here") + ");\n"
              "  }\n  return true;\n}\n";
        return name;
    }
    // The checks a function's wrapper makes: `names` are FTLC's types, in the order of clang's `arg<tag, i, T>`.
    String of(const Vec<String>& names, const String& tag, bool& found) {
        String asserts;
        for (usize i = 0; i < names.size(); ++i) {
            String start = "struct ftlc_bridge::arg<struct " + tag + ", " + std::to_string(i) + ", ";
            for (const auto& [title, r] : records) {
                if (!title.starts_with(start)) continue;
                found = true;
                if (r.members.empty()) break;
                StringView t = unqualified(r.members[0].type);
                while (t.ends_with("*")) t = unqualified(t.substr(0, t.size() - 1));
                if (records.find(String(t)) != records.end())
                    asserts += "  static_assert(" + of(String(t)) + "<typename ftlc_bridge::target<" + names[i] + ">::type>());\n";
                break;
            }
        }
        return asserts;
    }
};

Vec<String> words(String s) {
    for (char& c : s)
        if (c == ',') c = ' ';
    return split(s);
}

// How a direct call passes each of a function's types, the result first: 'i'nteger, 'f'loat, 'd'ouble, 'p'ointer or
// 'v'oid. Empty when a type needs the argument block, or a parameter would be on the stack.
String direct_types(const Records& records, usize count, const String& tag) {
    String all;
    int whole = 8, real = 8;
    for (usize i = 0; i < count; ++i) {
        String start = "struct ftlc_bridge::arg<struct " + tag + ", " + std::to_string(i) + ", ";
        char c = 0;
        for (const auto& [title, r] : records) {
            if (!title.starts_with(start)) continue;
            if (title == start + "void>") c = 'v';
            if (r.members.empty()) break;
            StringView type = unqualified(r.members[0].type);
            String like = scalar(type);
            if (type.starts_with("enum ") && !type.ends_with("]")) like = "'i'";
            if (!like.empty()) c = like[1] == 'p' ? 'p' : like[1] != 'f' ? 'i' : like.ends_with("4") ? 'f' : 'd';
            break;
        }
        if (!c || (i && --(c == 'f' || c == 'd' ? real : whole) < 0)) return {};
        all += c;
    }
    return all;
}

// For each function, the templates its checks need, the checks and its `direct_types`, each ended by a zero byte.
// Empty when clang printed no layouts.
String layout_checks(const Vec<Fn>& fns, const String& tag, StringView dump) {
    Records records = read_records(dump);
    Checks checks{records, "ftlc_bridge_same_" + tag + "_", {}, {}};
    String all;
    for (const Fn& f : fns) {
        Vec<String> names{f.result};
        for (const String& a : words(f.args)) names.push_back("decltype(" + a + ")");
        bool found = false;
        checks.code = String();
        String asserts = checks.of(names, "ftlc_bridge_tag_" + f.name, found);
        if (!found) return {};
        all += checks.code, all += '\0', all += asserts, all += '\0';
        all += direct_types(records, names.size(), "ftlc_bridge_tag_" + f.name), all += '\0';
    }
    return all;
}

// clang's errors, at their place when they are in the imported file.
void report(const FileIn& in, const String& path, StringView log) {
    bool any = false;
    for (usize i = 0; i < log.size();) {
        usize e = min(log.find("\n", i), log.size());
        StringView line = log.substr(i, e - i);
        i = e + 1;
        usize mark = line.find("error: ");
        if (mark == StringView::npos) continue;
        String text = "clang: " + String(line.substr(mark + 7));
        any = true;
        usize lineno = 0, col = 0, p = path.size();
        if (line.starts_with(path + ":")) {
            for (++p; p < line.size() && line[p] >= '0' && line[p] <= '9'; ++p) lineno = lineno * 10 + usize(line[p] - '0');
            for (++p; p < line.size() && line[p] >= '0' && line[p] <= '9'; ++p) col = col * 10 + usize(line[p] - '0');
        }
        usize at = 0;
        for (usize n = 1; lineno && n < lineno && at < in.bytes.size(); ++n) at = min(in.bytes.find("\n", at), in.bytes.size()) + 1;
        if (lineno) in.error(u32(min(at + (col ? col - 1 : 0), in.bytes.size())), text);
        else in.error(0, "clang: " + String(trim(line)));
    }
    if (!any) in.error(0, "clang failed: " + String(trim(log)));
}

void provide(const FileIn& in, Out& out) {
#ifndef FTL_OS_MACOS
    return in.error(0, "ftlc-bridge works on macOS only");
#endif
    // FTLC's own cache would not see a changed header, nor copy the dylib to FTLC_BRIDGE_OUT.
    Track::uncacheable("a bridge file");
    char real[4096];
    if (!realpath(String(in.path).c_str(), real)) return in.error(0, "cannot find the imported file's full path");
    String path = real, dir = path.substr(0, path.rfind("/")), base = path.substr(dir.size() + 1);
    base = base.substr(0, base.find("."));

    Vec<Fn> fns;
    String code = blank(in.bytes);
    if (!read_functions(in, code, fns)) return;
    Vec<String> flags;
    if (!read_directives(in, dir, flags)) return;

    String cxx = env("FTLC_BRIDGE_CXX"), cache = env("FTLC_BRIDGE_CACHE"), ship = env("FTLC_BRIDGE_OUT");
    if (cxx.empty()) cxx = "/usr/bin/clang++";
    if (cache.empty()) cache = env("HOME") + "/.cache/ftlc-bridge";
    if (cache[0] != '/') return in.error(0, "FTLC_BRIDGE_CACHE must be an absolute path");

    String tag = hash(path).substr(0, 8), file = "lib" + base + "-" + tag + ".dylib";
    // The templates come first, so that macros of the imported file cannot change them.
    String glue = String("// Generated by ftlc-bridge.\n#include <new>\n") + shared + clang_side
        + "#define BRIDGE\n#include " + cxx_string(path) + "\n";
    for (const Fn& f : fns) {
        String type = "ftlc_bridge::part<", of = ", decltype(&::" + f.name + ")>::type", params, values;
        for (usize i = 1, n = words(f.args).size(); i <= n; ++i) {
            String value = "ftlc_bridge_" + std::to_string(i);
            params += (i > 1 ? ", " : "") + type + std::to_string(i) + of + " " + value, values += ", " + value;
        }
        glue += "extern \"C\" __attribute__((visibility(\"default\"))) " + type + "0" + of + " ftlc_bridge_" + tag + "_" + f.name
            + "_direct(" + params + ") noexcept { return ftlc_bridge::ftlc_bridge_direct(&::" + f.name + values + "); }\n";
        glue += "extern \"C\" __attribute__((visibility(\"default\"))) void ftlc_bridge_" + tag + "_" + f.name
            + "(void* ftlc_bridge_p) noexcept { ftlc_bridge::ftlc_bridge_enter<struct ftlc_bridge_tag_" + f.name + ">(&::" + f.name + ", ftlc_bridge_p, \"" + f.name + "\"); }\n";
    }

    String key = String(version) + "\n" + toolchain(cxx) + "\n" + ship + "\n" + glue + String(in.bytes);
    for (const String& f : flags) key += "\n" + f;
    // A dylib's directory is named after the headers it was built from, so a built one never changes: programs
    // compiled earlier keep the library they were compiled with.
    String home = cache + "/" + hash(key), list = home + "/headers", headers, known, checks;
    read_file(list, headers), known = headers;
    String id = contents(headers), lib = home + "/" + id + "/" + file;
    bool built_before = !id.empty() && !access(lib.c_str(), R_OK) && !access((home + "/" + id + "/checks").c_str(), R_OK);

    if (!built_before) {
        char pid[24];
        std::snprintf(pid, sizeof pid, ".%d", int(getpid()));
        String temp = home + "/build" + pid, source = temp + ".mm", dep = temp + ".d", dump = temp + ".txt", built = temp + ".dylib";
        if (!make_dirs(home) || !write_file(source, glue)) return in.error(0, "cannot write to " + home);
        // LLVM's headers do not compile as Objective-C++, so only .mm files are.
        bool objc = path.ends_with(".mm");
        Vec<String> cmd = {cxx, "-std=c++20", "-O2"};
        if (objc) cmd.push_back("-fobjc-arc");
        for (const String& f : flags) cmd.push_back(f);
        for (const String& f : Vec<String>{"-fvisibility=hidden", "-shared", "-x", objc ? "objective-c++" : "c++", source, "-MD", "-MF", dep,
                                           "-Xclang", "-fdump-record-layouts-canonical",
                                           "-fno-color-diagnostics", "-fno-caret-diagnostics", "-install_name",
                                           ship.empty() ? file : "@executable_path/" + file,
                                           "-o", built})
            cmd.push_back(f);
        String log;
        int failed = run(cmd, dir, log, dump);
        if (!failed) {
            headers = headers_of(dep, dir, source), id = contents(headers), lib = home + "/" + id + "/" + file;
            String layouts, kept = home + "/" + id + "/checks";
            if (!read_file(dump, layouts) || (checks = layout_checks(fns, tag, layouts)).empty())
                failed = -1, log = "'" + cxx + "' does not print struct layouts (-fdump-record-layouts-canonical)";
            else if (id.empty() || !make_dirs(home + "/" + id) || !write_file(kept + pid, checks)
                || std::rename((kept + pid).c_str(), kept.c_str()) || (access(lib.c_str(), R_OK) && std::rename(built.c_str(), lib.c_str())))
                failed = -1, log = "cannot write to " + home;
        }
        for (const String& f : {source, dep, dump, built}) unlink(f.c_str());
        if (failed) return report(in, path, log);
    }
    if (headers != known) {
        char temp[24];
        std::snprintf(temp, sizeof temp, ".%d", int(getpid()));
        if (!write_file(list + temp, headers) || std::rename((list + temp).c_str(), list.c_str()))
            return in.error(0, "cannot write to " + home);
    }
    String install = ship.empty() ? lib : "@executable_path/" + file;
    if (!ship.empty()) {
        String bytes, to = ship + "/" + file, temp = to + ".new";
        if (!read_file(lib, bytes) || !make_dirs(ship) || !write_file(temp, bytes) || chmod(temp.c_str(), 0755)
            || std::rename(temp.c_str(), to.c_str()))
            return in.error(0, "cannot write " + to);
    }

    checks = String();
    if (!read_file(home + "/" + id + "/checks", checks)) return in.error(0, "cannot read " + home);
    usize next = 0;
    auto take = [&] {
        usize b = next, e = min(checks.find('\0', b), checks.size());
        next = e + 1;
        return checks.substr(min(b, checks.size()), e - min(b, e));
    };
    for (const Fn& f : fns) {
        String sym = "ftlc_bridge_" + tag + "_" + f.name;
        String wired, types, templates = take(), asserts = take(), direct = take();
        Vec<String> args = words(f.args);
        if (direct.size() == args.size() + 1) {
            auto shown = [](char c) { return c == 'v' ? "void" : c == 'p' ? "void*" : c == 'f' ? "float" : c == 'd' ? "double" : "long"; };
            String params, values;
            for (usize i = 0; i < args.size(); ++i) {
                char c = direct[i + 1];
                params += (i ? ", " : "") + String(shown(c));
                values += (i ? ", " : "") + String("(") + shown(c) + ")" + (c == 'p' ? "ftlc_bridge::wire(" + args[i] + ")" : args[i]);
            }
            sym += "_direct";
            out.code(templates + "extern \"C\" __attribute__((import_module(" + cxx_string(install) + "), import_name(\"" + sym + "\"))) "
                         + shown(direct[0]) + " " + sym + "(" + params + ");\n"
                     "inline " + f.result + " " + f.name + "(" + f.params + ") {\n" + asserts +
                     "  return " + (direct[0] == 'v' ? String() : "(" + f.result + ")") + sym + "(" + values + ");\n}\n", f.at);
            continue;
        }
        for (const String& a : args) {
            wired += (wired.empty() ? "" : ", ") + String("ftlc_bridge::wire(") + a + ")";
            types += ", decltype(ftlc_bridge::wire(" + a + "))";
        }
        bool none = f.result == "void";
        out.code(templates + "extern \"C\" __attribute__((import_module(" + cxx_string(install) + "), import_name(\"" + sym + "\"))) void "
                     + sym + "(void*);\n"
                 "inline " + f.result + " " + f.name + "(" + f.params + ") {\n" + asserts +
                 "  using ftlc_bridge_block = ftlc_bridge::block<" + f.result + types + ">;\n"
                 "  alignas(ftlc_bridge_block) unsigned char ftlc_bridge_raw[sizeof(ftlc_bridge_block)];\n"
                 "  auto* ftlc_bridge_b = reinterpret_cast<ftlc_bridge_block*>(ftlc_bridge_raw);\n"
                 "  ftlc_bridge_b->size = sizeof(ftlc_bridge_block);\n"
                 "  ::new (&ftlc_bridge_b->args) decltype(ftlc_bridge_b->args)(ftlc_bridge::make(" + wired + "));\n"
                 "  " + sym + "(ftlc_bridge_raw);\n"
                 + (none ? "" : "  return ftlc_bridge_b->result.value;\n") + "}\n", f.at);
    }
}

String support_text() { return String(shared) + ftlc_side; }

}

namespace {
const std::string ftlc_bridge_support = Ftl::Plugins::Bridge::support_text();
}
FTLC_PLUGIN({.name = "bridge", .support = ftlc_bridge_support.c_str(), .providers = {".mm", ".bridge.cpp"},
             .provide = Ftl::Plugins::Bridge::provide, .support_headers = {"new"}});
