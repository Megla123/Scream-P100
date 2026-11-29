#pragma once

#include <optional>
#include <string_view>

namespace scream {

enum class GenerationKind { unknown, single, batch, named };

struct GenerationCommand {
    GenerationKind kind;
    bool embeddings;
};

constexpr GenerationCommand generation_command(std::string_view name) noexcept {
    if (name == "GEN") return {GenerationKind::single, false};
    if (name == "BGEN") return {GenerationKind::batch, false};
    if (name == "GENI") return {GenerationKind::single, true};
    if (name == "BGENI") return {GenerationKind::batch, true};
    if (name == "GENERATE") return {GenerationKind::named, false};
    return {GenerationKind::unknown, false};
}

struct NativeCommandView {
    std::string_view name;
    std::optional<std::string_view> arguments;
};

constexpr NativeCommandView native_command(std::string_view line) noexcept {
    const auto space = line.find(' ');
    if (space == std::string_view::npos) return {line, std::nullopt};
    return {line.substr(0, space), line.substr(space + 1)};
}

struct NativeOptionView {
    std::string_view key;
    std::string_view value;
};

constexpr std::optional<NativeOptionView> native_option(std::string_view word) noexcept {
    const auto separator = word.find('=');
    if (separator == std::string_view::npos) return std::nullopt;
    return NativeOptionView{word.substr(0, separator), word.substr(separator + 1)};
}

// Flash-Next split historically accepts ASCII whitespace between fields.
// The Strata layer and Inkling protocols treat only literal spaces as separators.
enum class NativeDelimiter { space, ascii_whitespace };

template <NativeDelimiter Delimiter = NativeDelimiter::space>
class NativeArguments {
public:
    constexpr explicit NativeArguments(std::string_view arguments) noexcept : remaining_(arguments) {}

    constexpr std::string_view next() noexcept {
        trim_front();
        const auto word = front_word();
        remaining_.remove_prefix(word.size());
        return word;
    }

    constexpr std::string_view last() noexcept {
        const auto end = Delimiter == NativeDelimiter::space ? remaining_.find_last_not_of(' ')
                                                            : remaining_.find_last_not_of(separators());
        remaining_ = remaining_.substr(0, end == std::string_view::npos ? 0 : end + 1);
        const auto limit = Delimiter == NativeDelimiter::space ? remaining_.rfind(' ')
                                                              : remaining_.find_last_of(separators());
        const auto start = limit == std::string_view::npos ? 0 : limit + 1;
        const auto word = remaining_.substr(start);
        remaining_ = remaining_.substr(0, start);
        return word;
    }

    // Stop at the first positional field. The remaining prompt stays in the
    // original line and can contain multiple words for dialects that allow it.
    constexpr std::optional<NativeOptionView> next_option() noexcept {
        trim_front();
        const auto word = front_word();
        const auto option = native_option(word);
        if (option) remaining_.remove_prefix(word.size());
        return option;
    }

    constexpr std::string_view remaining() const noexcept { return remaining_; }

private:
    static constexpr std::string_view separators() noexcept {
        if constexpr (Delimiter == NativeDelimiter::space) return " ";
        return " \t\n\r\v\f";
    }

    constexpr void trim_front() noexcept {
        const auto start = Delimiter == NativeDelimiter::space ? remaining_.find_first_not_of(' ')
                                                              : remaining_.find_first_not_of(separators());
        remaining_.remove_prefix(start == std::string_view::npos ? remaining_.size() : start);
    }

    constexpr std::string_view front_word() const noexcept {
        const auto end = Delimiter == NativeDelimiter::space ? remaining_.find(' ')
                                                            : remaining_.find_first_of(separators());
        return remaining_.substr(0, end);
    }

    std::string_view remaining_;
};

}  // namespace scream
