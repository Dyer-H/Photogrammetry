#ifndef UNION_FIND_HPP
#define UNION_FIND_HPP

#include <vector>

//Chat Generated
class UnionFind {
  private:
    std::vector<size_t> m_parent;
    std::vector<size_t> m_size;

  public:
    explicit UnionFind(size_t num_observations);
    size_t find(size_t observation_id);
    void unite(size_t a, size_t b);
    std::vector<std::vector<size_t>> getComponents();
    size_t size() const;
};

#endif
