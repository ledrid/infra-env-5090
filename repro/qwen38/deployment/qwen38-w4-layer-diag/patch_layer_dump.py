"""Stage the last-token decoder dump in a separate diagnostic checkout."""
from pathlib import Path
import sys

p = Path(sys.argv[1]) / "csrc/models/qwen3_5/qwen3_5_decoderLayer.cpp"
source = p.read_text()
anchor = "    return std::make_tuple(hidden_states, residual);"
if source.count(anchor) != 1 or "W4_LAYER_DUMP_DIR" in source:
    raise SystemExit("Unexpected decoder source")
source = source.replace("#include <exception>", "#include <exception>\n#include <cstdlib>\n#include <fstream>")
source = source.replace(anchor, """    if (const char *dir = std::getenv("W4_LAYER_DUMP_DIR")) {
        if (runtime.device().index() == 0 && hidden_states->size(1) > 1) {
            const auto dump = [&](const infinilm::runtime::Tensor &t, const char *part) {
                if (!t || t->ndim() != 3 || t->size(0) != 1 ||
                    t->dtype() != infinilm::runtime::DataType::kFloat16 ||
                    t->strides()[2] != 1 || t->size(1) != hidden_states->size(1)) {
                    throw std::runtime_error("Unsupported layout for last-token W4 dump");
                }
                std::vector<uint16_t> row(t->size(2));
                const auto offset = (t->size(1) - 1) * t->strides()[1] * sizeof(uint16_t);
                runtime.memcpyD2H(row.data(), t->data() + offset, row.size() * sizeof(uint16_t));
                runtime.syncStream();
                const auto path = std::string(dir) + "/" + std::to_string(t->size(1)) +
                    "-" + std::to_string(layer_idx_) + "-" + part + ".f16";
                std::ofstream stream(path, std::ios::binary);
                stream.write(reinterpret_cast<const char *>(row.data()),
                             row.size() * sizeof(uint16_t));
                if (!stream) throw std::runtime_error("Cannot write W4 dump: " + path);
            };
            dump(hidden_states, "mlp");
            dump(residual, "residual");
        }
    }
""" + anchor)
p.write_text(source, newline="\n")
