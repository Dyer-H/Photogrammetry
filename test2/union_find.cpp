#include "union_find.hpp"

#include <numeric>
#include <utility>
#include <cstdint>

UnionFind::UnionFind(const std::vector<size_t>& image_ids) {

    size_t n = image_ids.size();

    m_parent.resize(n);
    m_size.resize(n, 1);
    m_images.resize(n);

    std::iota(m_parent.begin(), m_parent.end(), 0);

    for (size_t i = 0; i < n; i++) {
        m_images[i].insert(image_ids[i]);
    }
}

size_t UnionFind::find(size_t observation_id) {

    if (m_parent[observation_id] != observation_id) {
        m_parent[observation_id] =
            find(m_parent[observation_id]);
    }

    return m_parent[observation_id];
}

bool UnionFind::unite(size_t a, size_t b) {

    size_t root_a = find(a);
    size_t root_b = find(b);

    if (root_a == root_b)
        return true;

    // Check whether both components already contain
    // observations from the same image.
    for (size_t image : m_images[root_a]) {

        if (m_images[root_b].count(image) > 0) {
            return false;
        }
    }

    // Union by size.
    if (m_size[root_a] < m_size[root_b]) {
        std::swap(root_a, root_b);
    }

    m_parent[root_b] = root_a;
    m_size[root_a] += m_size[root_b];

    // Merge image metadata.
    for (size_t image : m_images[root_b]) {
        m_images[root_a].insert(image);
    }

    m_images[root_b].clear();

    return true;
}

std::vector<std::vector<size_t>>
UnionFind::getComponents() {

    std::vector<std::vector<size_t>> components;
    std::vector<size_t> root_to_component(m_parent.size(), SIZE_MAX);

    for (size_t i = 0; i < m_parent.size(); i++) {

        size_t root = find(i);

        if (root_to_component[root] == SIZE_MAX) {
            root_to_component[root] = components.size();
            components.emplace_back();
        }

        components[root_to_component[root]].push_back(i);
    }

    return components;
}

size_t UnionFind::size() const {
    return m_parent.size();
}
