#ifndef UNION_FIND_HPP
#define UNION_FIND_HPP

#include <vector>
#include <unordered_set>
#include <cstddef>

class UnionFind {
private:
    std::vector<size_t> m_parent;
    std::vector<size_t> m_size;

    // Images represented in each component.
    std::vector<std::unordered_set<size_t>> m_images;

public:
    explicit UnionFind(const std::vector<size_t>& image_ids);

    size_t find(size_t observation_id);

    // Returns false if merging would create
    // two observations from the same image.
    bool unite(size_t a, size_t b);

    std::vector<std::vector<size_t>> getComponents();
    size_t size() const;
};

#endif
