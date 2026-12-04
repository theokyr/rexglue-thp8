/**
 * @file        base/sha256.cpp
 * @brief       SHA-256 helpers over picosha2 (THP8)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <fstream>
#include <sstream>

#include <rex/crypto/sha256.h>

#include "picosha2/picosha2.h"

namespace rex::crypto {

std::string sha256(std::string_view data) {
  std::string hash_hex;
  picosha2::hash256_hex_string(data.begin(), data.end(), hash_hex);
  return hash_hex;
}

std::string sha256_file(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    return "";
  }
  std::ostringstream ss;
  ss << file.rdbuf();
  return sha256(ss.str());
}

}  // namespace rex::crypto
