#ifndef IMAGE_READER_HPP
#define IMAGE_READER_HPP

#include <opencv2/core/mat.hpp>
#include <string>
#include <vector>

class ImageReader {
  public:
    ImageReader(std::string dir_path);
    std::vector<cv::Mat> readImages();
    std::vector<cv::Mat> readCameras();

  private:
    std::string m_dir_path;
};

#endif
