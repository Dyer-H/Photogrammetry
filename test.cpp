#include <opencv2/opencv.hpp>
#include <opencv2/stitching/detail/camera.hpp>
#include <iostream>

int main()
{
    std::cout << "OpenCV version: "
              << CV_VERSION << std::endl;

    cv::Mat image = cv::Mat::zeros(2, 4, CV_8UC3);

    std::cout << image << std::endl;

    std::cout << "Something\n";

    return 0;
}
