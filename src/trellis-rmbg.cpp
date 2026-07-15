#include "preprocess.h"
#include "trellis_model.h"
#include "stb_image_write.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <models_dir> <input_image> <output_png> [gpu]\n", argv[0]);
        std::fprintf(stderr, "example: %s models assets/goblin.png out/goblin_cutout.png 0\n", argv[0]);
        return 1;
    }

    const std::string models_dir = argv[1];
    const std::string input_path = argv[2];
    const std::string output_png = argv[3];
    const int gpu = (argc > 4) ? std::atoi(argv[4]) : 0;

    trellis::Model bm = trellis::Model::load(models_dir + "/birefnet.gguf", gpu);

    int sz = 0;
    std::vector<unsigned char> cut = trellis::birefnet_cutout(
        input_path, bm, gpu < 0 ? 0 : gpu, sz);
    bm.free();

    if (cut.empty() || sz <= 0) {
        std::fprintf(stderr, "[trellis-rmbg] failed to create cutout from %s\n", input_path.c_str());
        return 2;
    }

    if (!stbi_write_png(output_png.c_str(), sz, sz, 3, cut.data(), sz * 3)) {
        std::fprintf(stderr, "[trellis-rmbg] failed to write %s\n", output_png.c_str());
        return 3;
    }

    std::printf("[trellis-rmbg] saved %s (%dx%d)\n", output_png.c_str(), sz, sz);
    return 0;
}
