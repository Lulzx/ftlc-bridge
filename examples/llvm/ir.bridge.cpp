// bridge-config: llvm-config --cxxflags --ldflags --libs core support irreader passes
// LLVM's C++ API, used from clang-built code behind a C-shaped boundary.
#include <cstring>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/raw_ostream.h>

// Optimizes textual IR at -O2. Returns the length written, or -1.
BRIDGE long optimize_ir(const char* text, long size, char* out, long capacity) {
    llvm::LLVMContext context;
    llvm::SMDiagnostic error;
    auto module = llvm::parseIR(llvm::MemoryBufferRef({text, size_t(size)}, "input"), error, context);
    if (!module) return -1;
    llvm::LoopAnalysisManager lam;
    llvm::FunctionAnalysisManager fam;
    llvm::CGSCCAnalysisManager cam;
    llvm::ModuleAnalysisManager mam;
    llvm::PassBuilder builder;
    builder.registerModuleAnalyses(mam);
    builder.registerCGSCCAnalyses(cam);
    builder.registerFunctionAnalyses(fam);
    builder.registerLoopAnalyses(lam);
    builder.crossRegisterProxies(lam, fam, cam, mam);
    builder.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O2).run(*module, mam);
    std::string result;
    llvm::raw_string_ostream(result) << *module;
    if (long(result.size()) >= capacity) return -1;
    std::memcpy(out, result.c_str(), result.size() + 1);
    return long(result.size());
}
