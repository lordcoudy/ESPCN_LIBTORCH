#include "espcn/eval.h"

#include "espcn/common.h"
#include "espcn/dataset.h"
#include "espcn/metrics.h"
#include "espcn/model.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <string>
#include <utility>

namespace espcn {

static std::string find_checkpoint(const Config& cfg) {
  const auto root = std::filesystem::path(cfg.model_dir);
  const auto dir = root / run_name(cfg);
  const std::regex checkpoint_pattern(
      std::to_string(cfg.upscale) + "x_epochs\\([0-9]+\\).*_ckp([0-9]+)\\.pt");

  auto find_best = [&](const auto& entries) {
    std::pair<bool, int> best_rank{false, -1};
    std::string best;
    for (const auto& entry : entries) {
      if (!entry.is_regular_file()) continue;
      auto path = entry.path();
      auto name = path.filename().string();
      const bool selected = name == best_checkpoint_marker;
      if (selected) {
        std::ifstream stream(path);
        if (!std::getline(stream, name) || std::filesystem::path(name).filename() != name) continue;
        path = path.parent_path() / name;
        if (!std::filesystem::is_regular_file(path)) continue;
      }
      const bool separable = name.find("_separable_") != std::string::npos;
      if (separable != cfg.separable) continue;

      std::smatch match;
      if (!std::regex_match(name, match, checkpoint_pattern)) continue;
      const std::pair rank{selected, std::stoi(match[1].str())};
      if (rank > best_rank) {
        best_rank = rank;
        best = path.string();
      }
    }
    return best;
  };

  if (std::filesystem::is_directory(dir)) {
    auto exact = find_best(std::filesystem::directory_iterator(dir));
    if (!exact.empty()) return exact;
  }
  if (std::filesystem::is_directory(root)) {
    return find_best(std::filesystem::recursive_directory_iterator(root));
  }
  return {};
}

int run_eval(const Config& cfg) {
  torch::manual_seed(cfg.seed);
  torch::set_num_threads(cfg.threads);

  const auto checkpoint = cfg.checkpoint.empty() ? find_checkpoint(cfg) : cfg.checkpoint;
  ensure(!checkpoint.empty(), "No compatible checkpoint found. Check --upscale and --separable, or provide --checkpoint.");

  const auto device = pick_device(cfg.cuda);
  ESPCN model(cfg.upscale, cfg.separable, cfg.dropout);
  model->to(device);
  std::cout << "Loading checkpoint: " << checkpoint << "\n";
  torch::load(model, checkpoint, device);

  auto test = Bsd500Dataset(cfg, Bsd500Dataset::Split::Test).map(torch::data::transforms::Stack<>());
  auto loader = torch::data::make_data_loader<torch::data::samplers::SequentialSampler>(
      std::move(test), torch::data::DataLoaderOptions().batch_size(cfg.test_batch).workers(cfg.num_workers));
  const auto metrics = evaluate(model, *loader, cfg, device);

  std::cout << "Avg PSNR: " << metrics.mean_psnr() << " dB\n";
  std::cout << "Max MSE:  " << metrics.max_mse << "\n";
  std::cout << "Min MSE:  " << metrics.min_mse << "\n";
  return 0;
}

}  // namespace espcn
