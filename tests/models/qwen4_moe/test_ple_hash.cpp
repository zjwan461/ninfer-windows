#include "models/qwen4_moe/execution/ple_hash.h"

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

using ninfer::models::qwen4_moe::execution::PleHashTables;
using ninfer::models::qwen4_moe::execution::ple_hash_ids;

// Hash tables of the shipped Qwen4-35B-A3B artifact (ple_layer_ids [1], ngram_size 3,
// heads_per_ngram 8). The expectations below were produced by the reference implementation
// (transformers Qwen4MoeTextNGramEmbedding + _shift_right_ignore_eos) with these exact tables.
PleHashTables tables() {
    PleHashTables out;
    out.multipliers      = {0x158eeb0ed789ULL, 0x124a0230ff35ULL, 0x752f6eb3ba7ULL};
    out.head_vocab_sizes = {10000019ULL, 10000079ULL, 10000103ULL, 10000121ULL, 10000139ULL,
                            10000141ULL, 10000169ULL, 10000189ULL, 10000223ULL, 10000229ULL,
                            10000247ULL, 10000253ULL, 10000261ULL, 10000271ULL, 10000303ULL,
                            10000339ULL};
    out.head_offsets     = {0ULL,        10000019ULL, 20000098ULL, 30000201ULL,
                            40000322ULL, 50000461ULL, 60000602ULL, 70000771ULL,
                            80000960ULL, 90001183ULL, 100001412ULL, 110001659ULL,
                            120001912ULL, 130002173ULL, 140002444ULL, 150002747ULL};
    out.ngram_size       = 3;
    out.heads_per_ngram  = 8;
    out.eos_token_id     = 248044;
    return out;
}

int failures = 0;

void expect(bool ok, const std::string& label) {
    if (!ok) {
        std::cerr << "FAIL: " << label << '\n';
        ++failures;
    }
}

void check(const char* label, std::vector<std::int32_t> context,
           std::vector<std::int32_t> ids, std::vector<std::uint64_t> expected) {
    std::vector<std::uint64_t> actual(ids.size() * 16, 0);
    ple_hash_ids(tables(), context.data(), ids.data(), static_cast<std::int32_t>(ids.size()),
                 actual.data());
    std::string name(label);
    expect(actual == expected, name + " rows");
    if (actual != expected) {
        for (std::size_t i = 0; i < actual.size(); ++i) {
            if (actual[i] != expected[i]) {
                std::cerr << "  first mismatch at row " << (i / 16) << " head " << (i % 16)
                          << ": " << actual[i] << " != " << expected[i] << '\n';
                break;
            }
        }
    }
}

} // namespace

int main() {
    check("fresh sequence with eos", {248044, 248044}, {279, 1234, 248044, 5678, 42},
          {1821787,   10793780,  26886874,  31645315,  48708312,  51487194,  62266851,  77824470,
           86585225,  97211973,  108535364, 118791164, 120098730, 139001708, 145090865, 155034757,
           2977878,   10239764,  27802997,  38722302,  49853233,  58880953,  65541657,  76327185,
           88272624,  91568945,  100110675, 119175919, 120172271, 135023372, 147465439, 154244032,
           2214598,   14205443,  27758312,  39956218,  40325075,  50500209,  62430895,  76073353,
           86708727,  96901845,  102935978, 110099236, 122916493, 137044328, 141445604, 155641133,
           6938543,   12717161,  27117441,  35450533,  45954518,  50218630,  61618129,  71706270,
           81636788,  98697596,  109564881, 116415948, 123246907, 136654700, 145913183, 158294739,
           5886634,   18932897,  28456258,  33963059,  40210686,  55395244,  68936608,  72563553,
           82727032,  97227755,  108878526, 118812032, 120835860, 136761516, 141075424, 157107338});

    check("mid sequence continuation", {100, 200}, {3, 4, 5, 6},
          {6025987,   19753475,  27324166,  35532090,  43765628,  53571060,  60878483,  78993391,
           82132957,  95039621,  103774550, 116691648, 127251666, 135458068, 147766751, 155452282,
           4596791,   15365946,  29675871,  37909117,  46143065,  54835878,  66534633,  73463331,
           82680887,  95666797,  104630968, 117621648, 121610732, 136600318, 142587999, 150614462,
           1682979,   11544855,  29490532,  30449967,  41409775,  53738815,  66343483,  79633004,
           85969028,  99618855,  100567690, 114217721, 125751007, 135167604, 141300896, 153202513,
           5777664,   16508759,  20806045,  39031000,  47257418,  59282828,  67638356,  77894697,
           84952014,  93428236,  108857645, 117334521, 121970435, 132765858, 141313483, 152184999});

    check("context ends on eos", {248044, 777}, {888, 999},
          {8632088,  18450691, 25089004, 37834396, 40808159, 58930708, 62939081, 74712278,
           87551564, 94656171, 104613728, 117481143, 120211688, 134726795, 144066203, 153554562,
           671230,   17724305, 25154511, 35955583, 46952405, 55964244, 62382034, 72970532,
           84620009, 94490176, 104252733, 114224588, 124226521, 134292422, 144977173, 156611660});

    if (failures == 0) {
        std::cout << "OK ple_hash\n";
    }
    return failures == 0 ? 0 : 1;
}