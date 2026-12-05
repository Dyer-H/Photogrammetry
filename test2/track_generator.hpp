#ifndef TRACK_GENERATOR_HPP
#define TRACK_GENERATOR_HPP

#include "feature.hpp"
#include "track.hpp"


class TrackGenerator{
  public:
    static std::vector<Track> generateTrack(Features& features);
};

#endif
