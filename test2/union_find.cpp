#include <numeric>
#include <utility>
#include <unordered_map>
#include "union_find.hpp"

//Chat Generated

// Initialize every observation as its own set.
UnionFind::UnionFind(size_t num_observations) {
  m_parent.resize(num_observations);
  m_size.resize(num_observations, 1);

  std::iota(m_parent.begin(), m_parent.end(), 0);
}

// Find the root of an observation.
// Uses path compression.
size_t UnionFind::find(size_t observation_id) {
  if (m_parent[observation_id] != observation_id) {
    m_parent[observation_id] = find(m_parent[observation_id]);
  }

  return m_parent[observation_id];
}

// Merge the sets containing two observations.
// Uses union by size.
void UnionFind::unite(size_t a, size_t b) {
  size_t root_a = find(a);
  size_t root_b = find(b);

  // Already in the same set.
  if (root_a == root_b) {
    return;
  }

  // Attach the smaller tree to the larger tree.
  if (m_size[root_a] < m_size[root_b]) {
    std::swap(root_a, root_b);
  }

  m_parent[root_b] = root_a;
  m_size[root_a] += m_size[root_b];
}

std::vector<std::vector<size_t>> UnionFind::getComponents() {
  std::unordered_map<size_t, std::vector<size_t>> components;

  // Group every observation by its root.
  for (size_t i = 0; i < m_parent.size(); i++) {
    size_t root = find(i);
    components[root].push_back(i);
  }

  // Convert the map into a vector of components.
  std::vector<std::vector<size_t>> result;
  result.reserve(components.size());

  for (auto& [root, elements] : components) {
    result.push_back(std::move(elements));
  }

  return result;
}


// Number of observations.
size_t UnionFind::size() const {
  return m_parent.size();
}
