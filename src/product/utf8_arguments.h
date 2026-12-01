// Process ingress for product executables.
//
// Windows hands a program its command line as UTF-16 and the C runtime narrows it with the ANSI
// code page, so a non-ASCII argument reaches `argv` as ANSI bytes rather than UTF-8: on a CJK
// system an argument such as a Chinese prompt becomes GBK, the template tokenizer rejects it as
// invalid UTF-8, and the prompt never reaches the model. Rebuilding the arguments from the wide
// command line keeps every ingress path UTF-8, so product code can treat `argv` uniformly on all
// platforms.
#pragma once

#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#include <cwchar>
#include <windows.h>
#include <shellapi.h>
#endif

namespace ninfer::product {

#if defined(_WIN32)
inline std::string utf8_from_wide(std::wstring_view text) {
    if (text.empty()) {
        return {};
    }
    const int length = static_cast<int>(text.size());
    const int bytes =
        ::WideCharToMultiByte(CP_UTF8, 0, text.data(), length, nullptr, 0, nullptr, nullptr);
    if (bytes <= 0) {
        return {};
    }
    std::string utf8(static_cast<std::size_t>(bytes), '\0');
    ::WideCharToMultiByte(CP_UTF8, 0, text.data(), length, utf8.data(), bytes, nullptr, nullptr);
    return utf8;
}
#endif

// The process arguments encoded as UTF-8.
inline std::vector<std::string> utf8_arguments(int argc, char** argv) {
#if defined(_WIN32)
    int wide_count = 0;
    wchar_t** wide = ::CommandLineToArgvW(::GetCommandLineW(), &wide_count);
    if (wide != nullptr) {
        std::vector<std::string> arguments;
        if (wide_count > 0) {
            arguments.reserve(static_cast<std::size_t>(wide_count));
            for (int index = 0; index < wide_count; ++index) {
                arguments.push_back(utf8_from_wide(
                    std::wstring_view(wide[index], std::wcslen(wide[index]))));
            }
            ::LocalFree(wide);
            return arguments;
        }
        ::LocalFree(wide);
    }
#endif
    std::vector<std::string> arguments;
    arguments.reserve(static_cast<std::size_t>(argc < 0 ? 0 : argc));
    for (int index = 0; index < argc; ++index) {
        arguments.emplace_back(argv[index] == nullptr ? "" : argv[index]);
    }
    return arguments;
}

// Owns the UTF-8 arguments and the NUL-terminated pointer array an `argc`/`argv` pair expects.
class Utf8CommandLine {
public:
    Utf8CommandLine(int argc, char** argv) : arguments_(utf8_arguments(argc, argv)) {
        pointers_.reserve(arguments_.size() + 1);
        for (std::string& argument : arguments_) {
            pointers_.push_back(argument.data());
        }
        pointers_.push_back(nullptr);
    }

    [[nodiscard]] int size() const { return static_cast<int>(arguments_.size()); }
    [[nodiscard]] char** data() { return pointers_.data(); }

private:
    std::vector<std::string> arguments_;
    std::vector<char*> pointers_;
};

} // namespace ninfer::product