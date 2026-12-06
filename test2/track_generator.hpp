#ifndef TRACK_GENERATOR_HPP
#define TRACK_GENERATOR_HPP

#include <vector>
#include <unordered_map>
#include "feature.hpp"
#include "observation.hpp"

class TrackGenerator{
  public:
    static void createGlobalFeatureIndex(Features& features);
    //call above before calling below
    static std::vector<std::vector<Observation>> generateTracks(Features& features);

  private:
    static inline std::unordered_map<Observation, size_t> m_obs_to_id;
    static inline std::unordered_map<size_t, Observation> m_id_to_obs;
};

#endif
