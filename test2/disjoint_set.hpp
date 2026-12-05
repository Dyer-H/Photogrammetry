#ifndef DISJOINT_SET_HPP
#define DISJOINT_SET_HPP

#include <vector>

class DisjointSet {
private:
    std::vector<size_t> parent;
    std::vector<size_t> rank;

public:
  explicit DisjointSet(size_t n): parent(n), rank(n, 0) {
    for (size_t i = 0; i < n; ++i)
     parent[i] = i;
  }

  size_t find(size_t x){
    if (parent[x] != x)
      parent[x] = find(parent[x]);

    return parent[x];
  }

  void unite(size_t a, size_t b){
    a = find(a);
    b = find(b);

    if (a == b)
      return;

    if (rank[a] < rank[b])
      std::swap(a, b);

    parent[b] = a;

    if (rank[a] == rank[b])
      rank[a]++;
  }
};

#endif
