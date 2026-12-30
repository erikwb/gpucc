#pragma once
#include <array>
#include <filesystem>
#include <string>
#include <vector>

// Resolve libstdc++ as a matched pair. The generic headers by themselves
// are insufficient, and host bits/c++config.h describes the wrong ABI.
inline void arm64_cxx_dirs(std::vector<std::string>& dirs,
                           const std::filesystem::path& root="/usr") {
    namespace fs=std::filesystem;
    std::array<unsigned,3> best{};
    fs::path generic, target;
    std::error_code ec;
    for (const auto& base : {root/"aarch64-linux-gnu/include/c++",root/"include/c++"}) {
        fs::directory_iterator it(base,ec), end;
        while (!ec && it!=end) {
            auto path=it->path();
            it.increment(ec);
            auto suffix=path.filename().string();
            std::array<unsigned,3> version{};
            unsigned part=0;
            bool digits=false;
            for (char c : suffix) {
                if (c=='.' && digits && part<2) { ++part; digits=false; }
                else if (c>='0' && c<='9' && version[part]<10000) {
                    digits=true;
                    version[part]=version[part]*10+unsigned(c-'0');
                } else { digits=false; break; }
            }
            if (!digits || !version[0] || version<=best) continue;
            fs::path abi;
            if (base==root/"include/c++") {
                for (const auto& cand : {
                         root/"include/aarch64-linux-gnu/c++"/suffix,
                         path/"aarch64-linux-gnu",
                         path/"aarch64-unknown-linux-gnu"}) {
                    std::error_code e2;
                    if (fs::is_regular_file(cand/"bits/c++config.h",e2)) { abi=cand; break; }
                }
            } else {
                abi=path/"aarch64-linux-gnu";
            }
            std::error_code error;
            if (abi.empty() || !fs::is_regular_file(abi/"bits/c++config.h",error) ||
                !fs::is_regular_file(path/"cstddef",error)) continue;
            generic=path;
            target=abi;
            best=version;
        }
    }
    if (generic.empty()) return;
    dirs.push_back(generic.string());
    dirs.push_back(target.string());
    if (fs::is_directory(generic/"backward",ec))
        dirs.push_back((generic/"backward").string());
}
