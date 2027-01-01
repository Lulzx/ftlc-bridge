// MIT License, see LICENSE
//
// `__import("saxpy.ptx")`: each kernel of a PTX file becomes a C++ function
// that launches it on the Apple GPU through CuMetal (libcumetal.dylib).
//
// `__import("saxpy.cu")` does the same for CUDA source, which CuMetal's compiler
// `cumetalc` turns into PTX first. Only its device code is used.
//
// The program imports CUDA's driver API from the library directly.
// Included after bridge.cpp, whose cache and process helpers it uses.

#include "plugin/plugin.h"
#include "support/track.h"

#include <cstdlib>

namespace Ftl::Plugins::Cuda {

using namespace Ftl::Plugin;

// LIB stands for the library's path.
constexpr const char* support = R"cc(
extern "C" __attribute__((import_module(LIB), import_name("cuInit"))) int ftlc_cuda_init(unsigned);
extern "C" __attribute__((import_module(LIB), import_name("cuDeviceGet"))) int ftlc_cuda_device(int*, int);
extern "C" __attribute__((import_module(LIB), import_name("cuCtxCreate"))) int ftlc_cuda_context(void**, unsigned, int);
extern "C" __attribute__((import_module(LIB), import_name("cuCtxGetCurrent"))) int ftlc_cuda_current(void**);
extern "C" __attribute__((import_module(LIB), import_name("cuCtxSetCurrent"))) int ftlc_cuda_use(void*);
extern "C" __attribute__((import_module(LIB), import_name("cuCtxSynchronize"))) int ftlc_cuda_wait();
extern "C" __attribute__((import_module(LIB), import_name("cuModuleLoadData"))) int ftlc_cuda_load(void**, const void*);
extern "C" __attribute__((import_module(LIB), import_name("cuModuleGetFunction"))) int ftlc_cuda_find(void**, void*, const char*);
extern "C" __attribute__((import_module(LIB), import_name("cuMemAlloc"))) int ftlc_cuda_alloc(unsigned long*, unsigned long);
extern "C" __attribute__((import_module(LIB), import_name("cuMemFree"))) int ftlc_cuda_free(unsigned long);
extern "C" __attribute__((import_module(LIB), import_name("cuMemcpyHtoD"))) int ftlc_cuda_upload(unsigned long, const void*, unsigned long);
extern "C" __attribute__((import_module(LIB), import_name("cuMemcpyDtoH"))) int ftlc_cuda_download(void*, unsigned long, unsigned long);
extern "C" __attribute__((import_module(LIB), import_name("cuGetErrorName"))) int ftlc_cuda_error_name(int, const char**);
extern "C" __attribute__((import_module(LIB), import_name("cuLaunchKernel"))) int ftlc_cuda_launch(
    void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**);

namespace gpu {

struct error : std::runtime_error {
    int code;
    error(const char* what, int c) : std::runtime_error(text(what, c)), code(c) {}
    static std::string text(const char* what, int c) {
        const char* name = nullptr;
        ftlc_cuda_error_name(c, &name);
        return std::string(what) + ": " + (name ? std::string(name) : "CUDA error " + std::to_string(c));
    }
};

namespace detail {
inline void check(int code, const char* what) {
    if (code) throw error(what, code);
}
inline void* make_context() {
    int device = 0;
    void* context = nullptr;
    check(ftlc_cuda_init(0), "cuInit");
    check(ftlc_cuda_device(&device, 0), "cuDeviceGet");
    check(ftlc_cuda_context(&context, 0, device), "cuCtxCreate");
    return context;
}
// CUDA has a current context for each thread: this one is set where there is none.
inline void ready() {
    static void* const context = make_context();
    void* current = nullptr;
    check(ftlc_cuda_current(&current), "cuCtxGetCurrent");
    if (!current) check(ftlc_cuda_use(context), "cuCtxSetCurrent");
}
inline void* load(const char* ptx) {
    void* module = nullptr;
    ready();
    check(ftlc_cuda_load(&module, ptx), "cuModuleLoadData");
    return module;
}
inline void* find(void* module, const char* name) {
    void* kernel = nullptr;
    ready();
    check(ftlc_cuda_find(&kernel, module, name), name);
    return kernel;
}
}

// Memory of the GPU for `size()` values. Freed with the object.
template <class T> class buffer {
    static_assert(std::is_trivially_copyable_v<T> && !std::is_const_v<T>, "a gpu::buffer holds plain values");
    unsigned long at_ = 0, size_ = 0;
    unsigned long transfer_address(unsigned long offset, unsigned long count, const char* what) const {
        if (offset > size_ || count > size_ - offset) throw std::out_of_range(what);
        return at_ + offset * sizeof(T);
    }
public:
    explicit buffer(unsigned long size) : size_(size) {
        if (size > ~0UL / sizeof(T)) throw std::length_error("gpu::buffer");
        detail::ready();
        if (size) detail::check(ftlc_cuda_alloc(&at_, size * sizeof(T)), "cuMemAlloc");
    }
    buffer(const T* data, unsigned long size) : buffer(size) { write(data, size); }
    explicit buffer(const std::vector<T>& v) : buffer(v.data(), v.size()) {}
    buffer(buffer&& o) noexcept : at_(o.at_), size_(o.size_) { o.at_ = o.size_ = 0; }
    buffer& operator=(buffer&& o) noexcept {
        std::swap(at_, o.at_), std::swap(size_, o.size_);
        return *this;
    }
    ~buffer() {
        if (at_) ftlc_cuda_free(at_);
    }
    unsigned long size() const { return size_; }
    unsigned long address() const { return at_; }
    void write(const T* data, unsigned long count, unsigned long offset = 0) {
        unsigned long addr = transfer_address(offset, count, "gpu::buffer::write");
        detail::ready();
        if (count) detail::check(ftlc_cuda_upload(addr, data, count * sizeof(T)), "cuMemcpyHtoD");
    }
    // Waits for the kernels launched before.
    void read(T* data, unsigned long count, unsigned long offset = 0) const {
        unsigned long addr = transfer_address(offset, count, "gpu::buffer::read");
        detail::ready();
        detail::check(ftlc_cuda_wait(), "cuCtxSynchronize");
        if (count) detail::check(ftlc_cuda_download(data, addr, count * sizeof(T)), "cuMemcpyDtoH");
    }
    std::vector<T> read() const {
        std::vector<T> v(size_);
        read(v.data(), size_);
        return v;
    }
};

inline void synchronize() {
    detail::ready();
    detail::check(ftlc_cuda_wait(), "cuCtxSynchronize");
}

// A launch runs grid * block threads.
struct grid {
    unsigned x, y, z;
    explicit grid(unsigned a, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
struct block {
    unsigned x, y, z;
    explicit block(unsigned a, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};

// What a kernel's parameters take. A host pointer is none of them.
template <class T> struct pointer {
    unsigned long value;
    pointer(const buffer<std::remove_const_t<T>>& b) : value(b.address()) {}
};
struct any_pointer {
    unsigned long value;
    template <class T> any_pointer(const buffer<T>& b) : value(b.address()) {}
};
template <class To> struct integer {
    To value;
    template <class T> requires ((std::is_integral_v<T> || std::is_enum_v<T>) && (sizeof(T) <= sizeof(To) || sizeof(T) == sizeof(int)))
    integer(T v) : value(static_cast<To>(v)) {}
};
// 64 bits that the PTX does not explain: an integer or the address of a buffer.
struct word {
    unsigned long value;
    template <class T> word(const buffer<T>& b) : value(b.address()) {}
    template <class T> requires (std::is_integral_v<T> || std::is_enum_v<T>) word(T v) : value(static_cast<unsigned long>(v)) {}
};
template <unsigned long Size> struct bytes {
    alignas(16) unsigned char value[Size];
    template <class T> requires (std::is_trivially_copyable_v<T> && !std::is_pointer_v<T> && sizeof(T) == Size)
    bytes(const T& v) { __builtin_memcpy(value, &v, Size); }
};

// A struct whose fields the kernel's compiler has described: Check compares them with T's.
template <unsigned long Size, class Check> struct record : bytes<Size> {
    template <class T> requires (std::is_trivially_copyable_v<T> && !std::is_pointer_v<T> && sizeof(T) == Size)
    record(const T& v) : bytes<Size>(v) { Check::template same<T>(); }
};
template <class Check> struct record_pointer {
    unsigned long value;
    template <class T> record_pointer(const buffer<T>& b) : value(b.address()) { Check::template same<T>(); }
};

namespace detail {
inline void launch(void* kernel, const char* name, grid g, block b, void** arguments) {
    ready();
    check(ftlc_cuda_launch(kernel, g.x, g.y, g.z, b.x, b.y, b.z, 0, nullptr, arguments, nullptr), name);
}
}
}
)cc";

bool word(char c) { return c == '_' || c == '$' || (c >= '0' && c <= '9') || ((c | 32) >= 'a' && (c | 32) <= 'z'); }
bool digit(char c) { return c >= '0' && c <= '9'; }

// A copy of the same length without comments and strings.
String blank(StringView s) {
    String o(s);
    for (usize i = 0; i < s.size();) {
        usize e = i + 1;
        if (s.substr(i, 2) == "//") e = min(s.find("\n", i), s.size());
        else if (s.substr(i, 2) == "/*") {
            usize close = s.find("*/", i + 2);
            e = close == StringView::npos ? s.size() : close + 2;
        } else if (s[i] == '"') e = min(min(s.find("\"", i + 1), s.find("\n", i + 1)), s.size() - 1) + 1;
        else {
            ++i;
            continue;
        }
        for (; i < e; ++i)
            if (o[i] != '\n') o[i] = ' ';
    }
    return o;
}

struct Tokens {
    StringView code;
    usize at;
    // A name, a directive, a number or one other character; empty at the end.
    StringView peek() {
        while (at < code.size() && (code[at] == ' ' || (code[at] >= '\t' && code[at] <= '\r'))) ++at;
        usize e = at;
        if (e < code.size() && (code[e] == '.' || code[e] == '%')) ++e;
        while (e < code.size() && word(code[e])) ++e;
        return code.substr(at, max(e, min(at + 1, code.size())) - at);
    }
    StringView next() {
        StringView t = peek();
        at += t.size();
        return t;
    }
    bool take(StringView want) { return peek() == want ? (next(), true) : false; }
};

// The parameter types in a mangled name such as _Z5saxpyfPKfPfj: numbers and pointers to numbers. Others are
// empty, and so are all of them when the name is not understood.
struct Mangled {
    struct Type {
        String shown;      // the C++ spelling, or empty
        int pointers = 0;
        String name = {};  // of a class or enum
    };
    StringView s;
    usize i = 0;
    Vec<Type> seen, arguments;  // what S_ and T_ refer to
    String template_text;      // the template arguments, as part of an identifier
    bool bad = false;

    static StringView builtin(char c) {
        switch (c) {
            case 'b': return "bool";
            case 'c': return "char";
            case 'a': return "signed char";
            case 'h': return "unsigned char";
            case 's': return "short";
            case 't': return "unsigned short";
            case 'i': return "int";
            case 'j': return "unsigned";
            case 'l': return "long";
            case 'm': return "unsigned long";
            case 'x': return "long long";
            case 'y': return "unsigned long long";
            case 'f': return "float";
            case 'd': return "double";
            default: return {};
        }
    }
    Type type() {
        if (i >= s.size()) return bad = true, Type{};
        char c = s[i++];
        if (StringView b = builtin(c); !b.empty()) return {String(b), 0};
        if (c == 'v') return {"void", 0};
        if (c == 'P' || c == 'K') {
            Type t = type();
            if (!t.shown.empty()) c == 'P' ? (t.shown += "*", ++t.pointers) : (t.shown = t.pointers ? t.shown + " const" : "const " + t.shown, 0);
            else if (c == 'P') ++t.pointers;
            return seen.push_back(t), t;
        }
        if ((c == 'S' || c == 'T') && i < s.size()) {
            const Vec<Type>& from = c == 'S' ? seen : arguments;
            usize n = 0;
            if (s[i] != '_') {
                for (; i < s.size() && (digit(s[i]) || (s[i] >= 'A' && s[i] <= 'Z')); ++i)
                    n = n * (c == 'S' ? 36 : 10) + usize(digit(s[i]) ? s[i] - '0' : s[i] - 'A' + 10);
                ++n;
            }
            if (i >= s.size() || s[i++] != '_' || n >= from.size()) return bad = true, Type{};
            Type t = from[n];
            if (c == 'T') seen.push_back(t);
            return t;
        }
        if (digit(c) || c == 'N') {
            i -= digit(c);
            Type t;
            while (!bad) {
                t.name += (t.name.empty() ? "" : "::") + String(name()), seen.push_back(t);
                if (i < s.size() && s[i] == 'I') {
                    Vec<Type> inner;
                    String text;
                    template_arguments(inner, text);
                    seen.push_back(t = {});
                    if (c == 'N' && (i >= s.size() || s[i] != 'E')) bad = true;
                }
                if (c != 'N' || i >= s.size() || s[i] == 'E') break;
            }
            if (c == 'N' && i++ >= s.size()) bad = true;
            return t;
        }
        return bad = true, Type{};
    }
    void template_arguments(Vec<Type>& to, String& text) {
        for (++i; !bad && i < s.size() && s[i] != 'E';) {
            usize from = i;
            if (s[i] == 'L') {
                while (i < s.size() && s[i] != 'E') ++i;
                from += 2;  // the number follows its type
                for (usize k = from; k < i; ++k) text += k == from ? "_" : "", text += word(s[k]) ? s[k] : '_';
                ++i, to.push_back({});
            } else {
                Type t = type();
                text += '_';
                for (char x : t.shown.empty() ? String(s.substr(from, i - from)) : t.shown) text += word(x) ? x : x == '*' ? 'p' : '_';
                to.push_back(t);
            }
        }
        if (i++ >= s.size()) bad = true;
    }
    StringView name() {
        usize n = 0;
        for (; i < s.size() && digit(s[i]) && n < s.size(); ++i) n = n * 10 + usize(s[i] - '0');
        if (!n || i + n > s.size()) return bad = true, StringView{};
        i += n;
        return s.substr(i - n, n);
    }
    // The function's own name, or an empty one. `scope` gets the namespaces around it.
    StringView read(Vec<Type>& types, Vec<StringView>& scope) {
        if (!s.starts_with("_Z")) return {};
        i = 2;
        bool nested = i < s.size() && s[i] == 'N', templated = false;
        StringView n;
        if (nested) ++i;
        for (;;) {
            n = name();
            if (bad) return scope.clear(), StringView{};
            if (!nested || i >= s.size() || !digit(s[i])) break;
            scope.push_back(n), seen.push_back({});
        }
        if (i < s.size() && s[i] == 'I') {
            seen.push_back({});
            template_arguments(arguments, template_text);
            templated = true;
        }
        if (nested && (i >= s.size() || s[i++] != 'E')) return scope.clear(), StringView{};
        if (templated && !bad) type();  // the result
        while (!bad && i < s.size()) types.push_back(type());
        if (bad) types.clear();
        else if (types.size() == 1 && types[0].shown == "void") types.clear();
        return n;
    }
};

struct Param {
    String name, type;
    u64 size = 0;
    bool pointer = false, array = false;
};
struct Kernel {
    String name;
    Vec<Param> params;
    u32 at;
};

bool read_params(const FileIn& in, Tokens& t, Kernel& k) {
    if (!t.take("(") || t.take(")")) return true;
    for (;;) {
        Param p;
        usize at = t.at;
        if (!t.take(".param")) return in.error(u32(at), "expected '.param' in the parameters of kernel '" + k.name + "'"), false;
        for (StringView x = t.next();; x = t.next()) {
            if (x == ".align") t.next();
            else if (x == ".ptr") p.pointer = true;
            else if (x == ".global" || x == ".const" || x == ".local" || x == ".shared" || x == ".param") continue;
            else if (x.starts_with(".") && x.size() > 1) p.type = String(x.substr(1));
            else {
                p.name = String(x);
                break;
            }
        }
        if (t.take("[")) {
            p.array = true;
            for (char c : t.next()) {
                if (!digit(c) || p.size > (u64{1} << 32)) return in.error(u32(at), "a parameter's size must be a number"), false;
                p.size = p.size * 10 + u64(c - '0');
            }
            t.take("]");
        }
        k.params.push_back(p);
        if (t.take(")")) return true;
        if (!t.take(",")) return in.error(u32(t.at), "expected ',' or ')' after a parameter of kernel '" + k.name + "'"), false;
    }
}

bool read_kernels(const FileIn& in, StringView code, Vec<Kernel>& kernels) {
    for (Tokens t{code, 0}; !t.peek().empty();) {
        u32 at = u32(t.at);
        if (t.next() != ".entry") continue;
        Kernel k{String(t.next()), {}, at};
        if (!read_params(in, t, k)) return false;
        bool again = false;  // declared first, defined later
        for (const Kernel& o : kernels) again |= o.name == k.name;
        if (!again) kernels.push_back(k);
    }
    if (kernels.empty()) return in.error(0, "no kernel to import: the file has no '.entry'"), false;
    return true;
}

// The type of a launch function's parameter, and how the kernel's argument is reached from it.
bool spell(const Param& p, const Mangled::Type* cxx, const String& record, String& type, String& value) {
    StringView t = p.type;
    usize bits = 0;
    for (char c : t)
        if (digit(c)) bits = bits * 10 + usize(c - '0');
    value = ".value";
    if (p.array && !record.empty())
        return type = "gpu::record<" + std::to_string(p.size * max<usize>(bits / 8, 1)) + ", ::" + record + ">", p.size > 0;
    if (bits == 64 && cxx && cxx->pointers == 1 && !record.empty()) return type = "gpu::record_pointer<::" + record + ">", true;
    if (p.array) return type = "gpu::bytes<" + std::to_string(p.size * max<usize>(bits / 8, 1)) + ">", p.size > 0;
    bool known = cxx && !cxx->shown.empty();
    if (bits == 64 && cxx && cxx->pointers == 1 && known && cxx->shown != "void*" && cxx->shown != "const void*")
        return type = "gpu::pointer<" + cxx->shown.substr(0, cxx->shown.size() - 1) + ">", true;
    struct { const char* name; usize bits; } const plain[] = {
        {"bool", 8}, {"char", 8}, {"signed char", 8}, {"unsigned char", 8}, {"short", 16}, {"unsigned short", 16}, {"int", 32},
        {"unsigned", 32}, {"long", 64}, {"unsigned long", 64}, {"long long", 64}, {"unsigned long long", 64}, {"float", 32}, {"double", 64}};
    for (const auto& k : plain)
        if (known && cxx->shown == k.name && bits == k.bits) return type = k.name, value = {}, true;
    if (bits == 64 && (p.pointer || (cxx && cxx->pointers))) return type = "gpu::any_pointer", true;
    if (t == "f32") return type = "float", value = {}, bits == 32;
    if (t == "f64") return type = "double", value = {}, bits == 64;
    if (t.empty() || (t[0] != 'u' && t[0] != 's' && t[0] != 'b')) return false;
    if (bits == 64) return type = "gpu::word", true;
    // .b32 may hold a float as well as an integer.
    if (bits == 32 && t[0] == 'b') return type = "gpu::bytes<4>", true;
    type = bits == 32 ? "gpu::integer<unsigned>" : bits == 16 ? "gpu::integer<unsigned short>" : "gpu::integer<unsigned char>";
    return bits == 32 || bits == 16 || bits == 8;
}

String identifier(StringView s) {
    String o;
    for (char c : s) o += word(c) && c != '$' ? c : '_';
    return o;
}

String hash(StringView s) {
    u64 a = 0xcbf29ce484222325;
    for (char c : s) a = (a ^ u8(c)) * 0x100000001b3;
    return std::to_string(a);
}

void declare(const FileIn& in, Out& out, StringView ptx, bool from_cuda, const Bridge::Records& records) {
    FileIn text = in;
    text.bytes = ptx;
    Vec<Kernel> kernels;
    String code = blank(ptx);
    if (ptx.find('\0') != StringView::npos) return in.error(0, "not a PTX text file");
    if (from_cuda && code.find(".entry") == String::npos) return in.error(0, "no kernel to import: the file has no __global__ function");
    if (!read_kernels(text, code, kernels)) return;
    String module = "ftlc_ptx_" + hash(String(in.path) + "\n" + String(ptx));
    out.code("inline void* " + module + "() {\n  static void* const module = gpu::detail::load(", 0);
    out.string(ptx, 0);
    out.code(");\n  return module;\n}\n", 0);

    struct Launch {
        String name, suffix, open, close, params, types, values, symbol;
        u32 at;
    };
    // For a struct of the kernels: a class with a check of Bridge's, or an empty name when clang did not describe it.
    Bridge::Checks checks{records, "ftlc_cuda_same_" + hash(in.path) + "_", {}, {}};
    String checkers;
    Vec<String> checked;
    auto record_of = [&](const Mangled::Type& t) {
        if (t.name.empty() || t.pointers > 1) return String();
        for (StringView kind : {"struct ", "class ", "union ", ""}) {
            String title = String(kind) + t.name;
            if (records.find(title) == records.end()) continue;
            String check = checks.of(title), name = check + "_type";
            if (!contains(checked, name))
                checked.push_back(name), checkers += "struct " + name + " { template <class T> static consteval bool same() { return " + check + "<T>(); } };\n";
            return name;
        }
        return String();
    };
    Vec<Launch> launches;
    for (const Kernel& k : kernels) {
        Vec<Mangled::Type> types;
        Mangled mangled{k.name, 0, {}, {}, {}, false};
        Vec<StringView> scope;
        Launch l;
        l.name = String(mangled.read(types, scope)), l.suffix = mangled.template_text, l.symbol = cxx_string(k.name), l.at = k.at;
        for (StringView n : scope) {
            if (n.starts_with("_GLOBAL__N")) continue;  // an unnamed namespace
            l.open += "namespace " + String(n) + " {\n", l.close += "}\n";
        }
        if (from_cuda) {
            usize at = l.name.empty() ? in.bytes.find(k.name + "(") : in.bytes.find(l.name + "(");
            l.at = at == StringView::npos ? 0 : u32(at);
        }
        if (types.size() != k.params.size()) types.clear();
        if (l.name.empty()) l.name = identifier(k.name);
        for (usize i = 0; i < k.params.size(); ++i) {
            String type, value, arg = "ftlc_" + std::to_string(i);
            if (!spell(k.params[i], types.empty() ? nullptr : &types[i], types.empty() ? String() : record_of(types[i]), type, value))
                return in.error(l.at, "kernel '" + k.name + "' has a parameter of type '." + k.params[i].type + "', which cannot be passed");
            l.types += ", " + type, l.params += ", " + type + " " + arg;
            l.values += (i ? ", " : "") + String("&") + arg + value;
        }
        launches.push_back(l);
    }
    if (!checkers.empty()) out.code(checks.code + checkers, launches[0].at);
    for (const Launch& l : launches) {
        // Instances of a template are overloads; those that differ in nothing else get their arguments in the name.
        bool twice = false;
        for (const Launch& o : launches) twice |= &o != &l && o.name == l.name && o.open == l.open && o.types == l.types;
        out.code(l.open + "inline void " + l.name + (twice ? l.suffix : String()) + "(gpu::grid ftlc_grid, gpu::block ftlc_block" + l.params + ") {\n"
                 "  static void* const kernel = gpu::detail::find(::" + module + "(), " + l.symbol + ");\n"
                 "  void* arguments[] = {" + (l.values.empty() ? String("nullptr") : l.values) + "};\n"
                 "  gpu::detail::launch(kernel, " + l.symbol + ", ftlc_grid, ftlc_block, arguments);\n}\n" + l.close, l.at);
    }
}

// ---- CUDA source ---------------------------------------------------------------

// The clang that cumetalc would use.
String find_clang() {
    for (const char* name : {"CUMETAL_CUDA_CLANG", "CUMETAL_CLANG"})
        if (String v = Bridge::env(name); !v.empty()) return v;
    for (const char* path : {"/opt/homebrew/opt/llvm/bin/clang++", "/usr/local/opt/llvm/bin/clang++"})
        if (!access(path, X_OK)) return path;
    return "clang++";
}

bool compile(const FileIn& in, String& ptx, String& layouts) {
    char real[4096];
    if (!realpath(String(in.path).c_str(), real)) return in.error(0, "cannot find the imported file's full path"), false;
    String path = real, dir = path.substr(0, path.rfind("/"));
    String tool = Bridge::env("FTLC_BRIDGE_CUMETALC"), cache = Bridge::env("FTLC_BRIDGE_CACHE");
    if (tool.empty()) tool = "/opt/homebrew/opt/cumetal/bin/cumetalc";
    if (cache.empty()) cache = Bridge::env("HOME") + "/.cache/ftlc-bridge";
    if (cache[0] != '/') return in.error(0, "FTLC_BRIDGE_CACHE must be an absolute path"), false;
    if (!realpath(tool.c_str(), real))
        return in.error(0, "no cumetalc at " + tool + ": brew install lulzx/tap/cumetal, or set FTLC_BRIDGE_CUMETALC"), false;

    Vec<String> flags;
    for (usize i = 0; i < in.bytes.size();) {
        usize e = min(in.bytes.find("\n", i), in.bytes.size());
        StringView line = Bridge::trim(in.bytes.substr(i, e - i));
        u32 at = u32(i);
        i = e + 1;
        if (!line.starts_with("// bridge:")) continue;
        for (const String& f : Bridge::split(line.substr(10))) {
            if (f.size() < 3 || (!f.starts_with("-I") && !f.starts_with("-D")))
                return in.error(at, "'" + f + "' is not a flag a CUDA file may give cumetalc: only -I and -D are"), false;
            flags.push_back(f);
        }
    }
    String clang = find_clang(), key = String("cuda 2\n") + Bridge::toolchain(real) + "\n" + clang + "\n" + path;
    if (realpath(clang.c_str(), real)) key += String("\n") + real;
    for (const char* name : {"CUMETAL_ROOT", "CUMETAL_TOOLKIT_ROOT"}) key += String("\n") + name + "=" + Bridge::env(name);
    for (const String& f : flags) key += "\n" + f;
    String home = cache + "/" + Bridge::hash(key), list = home + "/headers", headers, known;
    Bridge::read_file(list, headers), known = headers;
    String id = Bridge::contents(headers);
    auto store = [&](const String& name, StringView bytes) {
        String to = home + "/" + name, temp = to + "." + std::to_string(getpid());
        return Bridge::write_file(temp, bytes) && !std::rename(temp.c_str(), to.c_str());
    };
    if (id.empty() || !Bridge::read_file(home + "/" + id + ".ptx", ptx) || !Bridge::read_file(home + "/" + id + ".layouts", layouts)) {
        // cumetalc runs clang through a script that also asks for the headers it reads and the layouts of structs.
        // macOS spends 0.4 s on the first run of a new script, so all builds share one and get their paths from the
        // environment, which env sets for this process alone.
        StringView text = "#!/bin/sh\ncase \" $* \" in\n*' --cuda-device-only '*) exec \"$FTLC_BRIDGE_CLANG\" \"$@\""
                          " -Xclang -fdump-record-layouts-canonical -MD -MF \"$FTLC_BRIDGE_DEP\" > \"$FTLC_BRIDGE_DUMP\" ;;\n"
                          "esac\nexec \"$FTLC_BRIDGE_CLANG\" \"$@\"\n";
        String base = home + "/build." + std::to_string(getpid()), script = cache + "/clang-" + Bridge::hash(text) + ".sh",
               out = base + ".ptx", dep = base + ".d", dump = base + ".txt", temp = base + ".sh", log, old;
        ptx = String(), layouts = String();
        if (!Bridge::make_dirs(home)) return in.error(0, "cannot write to " + home), false;
        if (!Bridge::read_file(script, old) || old != text || access(script.c_str(), X_OK)) {
            if (!Bridge::write_file(temp, text) || chmod(temp.c_str(), 0755) || std::rename(temp.c_str(), script.c_str()))
                return in.error(0, "cannot write to " + cache), false;
        }
        Vec<String> cmd = {"/usr/bin/env", "FTLC_BRIDGE_CLANG=" + clang, "FTLC_BRIDGE_DEP=" + dep, "FTLC_BRIDGE_DUMP=" + dump,
                           tool, path, "--emit", "ptx", "-o", out, "--overwrite", "--cuda-clang", script};
        for (const String& f : flags) cmd.push_back(f);
        int failed = Bridge::run(cmd, dir, log);
        if (!failed) {
            headers = Bridge::headers_of(dep, dir, {}), id = Bridge::contents(headers);
            if (id.empty() || !Bridge::read_file(out, ptx) || !Bridge::read_file(dump, layouts) || !store(id + ".layouts", layouts)
                || !store(id + ".ptx", ptx))
                failed = -1, log = "cannot write to " + home;
        }
        for (const String& f : {out, dep, dump}) unlink(f.c_str());
        if (failed) return Bridge::report(in, path, log), false;
    }
    if (headers != known && !store("headers", headers)) return in.error(0, "cannot write to " + home), false;
    return true;
}

void provide(const FileIn& in, Out& out) {
#ifndef FTL_OS_MACOS
    return in.error(0, "CUDA kernels are imported on macOS only");
#endif
    if (!in.path.ends_with(".cu")) {
        if (!Bridge::env("FTLC_BRIDGE_CUMETAL").empty()) Track::uncacheable("FTLC_BRIDGE_CUMETAL");
        return declare(in, out, in.bytes, false, {});
    }
    Track::uncacheable("a CUDA file");  // FTLC's own cache would not see its headers
    String ptx, layouts;
    if (compile(in, ptx, layouts)) declare(in, out, ptx, true, Bridge::read_records(layouts));
}

String support_text() {
    const char* v = std::getenv("FTLC_BRIDGE_CUMETAL");
    String path = cxx_string(v && *v ? v : "/opt/homebrew/opt/cumetal/lib/libcumetal.dylib"), s = support;
    for (usize i = 0; (i = s.find("(LIB)", i)) != String::npos;) s = s.substr(0, i + 1) + path + s.substr(i + 4);
    return s;
}

}

namespace {
const std::string ftlc_cuda_support = Ftl::Plugins::Cuda::support_text();
}
FTLC_PLUGIN({.name = "cuda", .support = ftlc_cuda_support.c_str(), .providers = {".ptx", ".cu"}, .provide = Ftl::Plugins::Cuda::provide,
             .support_headers = {"new", "stdexcept", "string", "type_traits", "utility", "vector"}, .uses = {"bridge"}});
