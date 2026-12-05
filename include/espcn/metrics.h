#pragma once

#include "espcn/config.h"
#include "espcn/model.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace espcn {

struct ImageMetrics {
  double sum_mse = 0.0;
  double sum_psnr = 0.0;
  double min_mse = std::numeric_limits<double>::infinity();
  double max_mse = 0.0;
  std::size_t count = 0;

  void add(const torch::Tensor& output, const torch::Tensor& target) {
    auto errors = (output - target).square().flatten(1).mean(1).to(torch::kCPU, torch::kDouble);
    const auto* values = errors.const_data_ptr<double>();
    for (int64_t i = 0; i < errors.numel(); ++i) {
      const double mse = values[i];
      sum_mse += mse;
      sum_psnr += -10.0 * std::log10(mse + 1e-10);
      min_mse = std::min(min_mse, mse);
      max_mse = std::max(max_mse, mse);
      ++count;
    }
  }

  double mean_mse() const { return sum_mse / static_cast<double>(count); }
  double mean_psnr() const { return sum_psnr / static_cast<double>(count); }
};

template <typename Loader>
ImageMetrics evaluate(ESPCN& model, Loader& loader, const Config& cfg, torch::Device device) {
  model->eval();
  torch::InferenceMode guard;
  ImageMetrics metrics;
  for (auto& batch : loader) {
    auto x = batch.data.to(device, /*non_blocking=*/cfg.cuda);
    auto y = batch.target.to(device, /*non_blocking=*/cfg.cuda);
    if (cfg.channels_last) {
      x = x.contiguous(torch::MemoryFormat::ChannelsLast);
      y = y.contiguous(torch::MemoryFormat::ChannelsLast);
    }
    metrics.add(model->forward(x), y);
  }
  return metrics;
}

}  // namespace espcn
