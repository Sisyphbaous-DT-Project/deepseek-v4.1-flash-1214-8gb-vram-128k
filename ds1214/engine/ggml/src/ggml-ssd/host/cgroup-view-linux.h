#pragma once

#include <cstdint>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>

namespace ssd::host {

inline std::optional<std::string> linux_cgroup_v2_view(bool filesystems_verified, std::uint64_t namespace_inode,
        std::string_view device, std::string_view membership, std::string_view mounts) {
    // Linux include/linux/proc_ns.h assigns this reserved inode to init_cgroup_ns.
    constexpr std::uint64_t initial_cgroup_ns_inode = 0xEFFFFFFB;
    constexpr std::string_view group_prefix = "0::";
    constexpr std::string_view mountpoint = "/sys/fs/cgroup";
    constexpr std::string_view nested_mount = "/sys/fs/cgroup/";
    if (!filesystems_verified || namespace_inode != initial_cgroup_ns_inode || device.empty() ||
            membership.size() < group_prefix.size() + 2 || membership.back() != '\n' ||
            membership.substr(0, group_prefix.size()) != group_prefix ||
            membership.find('\n') != membership.size() - 1 || mounts.empty() || mounts.back() != '\n') {
        return std::nullopt;
    }
    const auto path = membership.substr(group_prefix.size(), membership.size() - group_prefix.size() - 1);
    if (path.front() != '/' || (path.size() > 1 && path.back() == '/')) { return std::nullopt; }
    for (std::size_t i = 1; i < path.size();) {
        const auto slash = path.find('/', i);
        const auto component = path.substr(i, slash == std::string_view::npos ? slash : slash - i);
        if (component.empty() || component == "." || component == "..") { return std::nullopt; }
        for (const unsigned char c : component) {
            if (c <= ' ' || c >= 127 || c == '\\') { return std::nullopt; }
        }
        if (slash == std::string_view::npos) { break; }
        i = slash + 1;
    }

    std::istringstream input{std::string(mounts)};
    std::string line;
    bool seen = false;
    while (std::getline(input, line)) {
        std::istringstream fields(line);
        std::string id, parent, mount_device, root, target, options, field;
        if (!(fields >> id >> parent >> mount_device >> root >> target >> options)) { return std::nullopt; }
        if (target.compare(0, nested_mount.size(), nested_mount) == 0) { return std::nullopt; }
        if (target != mountpoint) { continue; }
        if (seen || mount_device != device || root != "/") { return std::nullopt; }
        while (fields >> field && field != "-") {}
        std::string type, source, super_options;
        if (field != "-" || !(fields >> type >> source >> super_options) || type != "cgroup2" || fields >> field) {
            return std::nullopt;
        }
        seen = true;
    }
    if (!seen) { return std::nullopt; }
    return std::string(path);
}

}  // namespace ssd::host
