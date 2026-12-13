# Qwen4-35B-A3B 鍏煎鎬у垎鏋?

鐘舵€侊細`analysis/qwen4-35b-a3b` 鍒嗘敮銆?*搂1鈥撀?0 鏄€傞厤鍓嶇殑鍙鎬у垎鏋愶紙淇濈暀浣滆儗鏅級锛涘疄鐜般€佸綋鍓嶇姸鎬佷笌楠屾敹璇佹嵁浠?搂12 涓哄噯銆?* 涓棿鍑犺妭锛埪?1.x锛夋槸褰撴椂鐨勮繃绋嬭褰曪紝鍏朵腑鑻ュ共鏉″凡琚悗缁彁浜ゆ帹缈伙紝闃呰鏃朵互 搂12 鐨勮〃鏍间负鏉冨▉銆?
鍒嗘瀽瀵硅薄锛歁odelScope `Qwen/Qwen4-35B-A3B` 鐨勫疄闄?checkpoint锛坄config.json`銆乣model.safetensors.index.json`銆佸垎鐗囧ご銆乼okenizer 璧勬簮锛夛紝浠ュ強鍏紑鐨勫弬鑰冨疄鐜?`transformers` 涓荤嚎鐨?`modeling_qwen4_moe.py`銆?

缁撹鍏堣锛?*鑳介€傞厤锛屼絾涓嶆槸"鍔犱釜 recipe"绾у埆鐨勯€傞厤锛岃€屾槸涓€娆℃灦鏋勬墿灞曘€?* 璇█涓诲共鏈?78% 鐨勮绠楀潡涓庣幇鏈?Qwen3.5-35B-A3B 鍚屾瀯锛圙DN + MoE 閫愬眰澶嶇敤锛夛紝浣嗗浜嗕笁涓繀椤诲疄鐜扮殑鏂伴儴浠垛€斺€擰SA 鍧楃█鐤忔敞鎰忓姏锛堝惈 indexer锛夈€丠yper-Connection 鍥涙祦娈嬪樊銆丯-gram/PLE 娈嬪樊鈥斺€斾互鍙婁竴澶勮涔夊彉鏇达紙RMSNorm 鐨?`1+w` 涓?GDN 杈撳嚭闂ㄧ殑 sigmoid锛夈€傚墠绔紙tokenizer 涓?chat template锛夊弽鑰屾槸鏈€鐪佷簨鐨勪竴鍧楋紝鏈枃宸茬敤瀹為檯璧勬簮楠岃瘉杩囥€?

鍦?RTX 4080 SUPER 32GB锛坰m_89锛変笂锛屽悎鐞嗙洰鏍囨槸 q4 涓诲共 + 涓绘満椹荤暀 PLE + 鈮?62k 涓婁笅鏂囷紱1M 涓婁笅鏂囬渶瑕?FP8/INT8 KV 涓斾粛鍋忕揣銆?6GB 鐨?5060 Ti 瑁呬笉涓?q4 涓诲共锛屼笉鏀寔璇ユā鍨嬨€?

---

## 1. 瑙勬牸鏍稿锛堟潵鑷疄闄?checkpoint锛?

| 椤圭洰 | 鍊?| 鏉ユ簮 |
|---|---|---|
| 鏋舵瀯 | `Qwen4MoeForConditionalGeneration` / `qwen4_moe`锛堟枃鏈?`qwen4_moe_text`锛岃瑙?`qwen4_moe_vision`锛?| `out/qwen4-35b-a3b/config.json` |
| 鎬诲弬鏁?| 56.82B锛圔F16 113.65GB / 33 鍒嗙墖锛屾瘡鐗?3.84GB锛?| `model.safetensors.index.json` `metadata.total_size=113646523896` |
| 婵€娲诲弬鏁?| ~3B | 256 涓撳 top-8 + 1 鍏变韩 |
| 灞傛暟 | 40 = 10 缁?脳锛?脳 GDN + 1脳 QSA锛?| `layer_types` 閫愬眰鏄惧紡缁欏嚭 |
| 闅愯棌缁?/ 娈嬪樊瀹?| 2048 / **8192**锛坄hc_count=4` 鍥涙祦娈嬪樊锛?| `hidden_size`, `hc_count`, `hc_lowrank=256` |
| QSA | 16 Q / 2 KV锛宍head_dim 256`锛宲artial-rotary 0.25锛宮RoPE `[11,11,10]` | config |
| indexer | 4 Q / 1 KV锛宍indexer_head_dim 128`锛屾寜 4 token 涓€缁勬墦鍒嗭紝閫?512 缁勶紙2048 token锛?| config + 鍙傝€冨疄鐜?|
| GDN | 16 key / 32 value head锛宍head_dim 128`锛宑onv kernel 4 | config |
| MoE | 256 璺敱涓撳 top-8 + 1 鍏变韩锛宍moe_intermediate 512` | config |
| PLE | 20.48B 鍙傛暟锛?28 涓?ngram 鍒嗙墖锛宍ple_layer_ids [2]`锛堟潈閲嶅湪 `layers.1.ple`锛夛紝`ple_embed_dim 2048` | config + 鍒嗙墖澶村疄娴?|
| 璇嶈〃 / 浣嶇疆 | 248320 / 1048576 | config |
| 瑙嗚濉?| depth 27銆乭idden 1152銆乮nter 4304銆?6 heads銆乸atch 16銆乵erge 2脳2 | config锛屼笌 Qwen3.5 瑙嗚濉斿嚑浣曚竴鑷?|
| MTP | 1 灞傦紝鐙珛 `fc_embedding`/`fc_hidden`锛岃嚜甯?QSA + HC锛? draft | config + 寮犻噺琛?|

鍙傛暟棰勭畻锛堢敤浜庢樉瀛樿鍒掞級锛?

| 缁勬垚 | 鍙傛暟閲?| BF16 | q8 | q5 | q4 |
|---|---|---|---|---|---|
| 涓诲共锛?0 灞?+ embed + head锛?| 36.34B | 72.7GB | 38.6GB | 23.9GB | 19.3GB |
| PLE | 20.48B | 41.0GB | 21.8GB | 13.4GB | 10.9GB |
| MTP | ~0.8B | 1.6GB | 0.9GB | 0.5GB | 0.4GB |
| 瑙嗚濉?| ~0.44B | 0.9GB | 0.5GB | 0.3GB | 0.2GB |

閫愬眰鍙傛暟锛堢害 8.52 浜?灞傦級锛氳矾鐢?0.52M + 涓撳 805.3M + 鍏变韩涓撳 3.15M + 鍏变韩闂?2K + GDN 33.7M 鎴?QSA 37.0M + 涓や釜 Hyper-Connection 鍚?4.3M銆?

---

## 2. 涓庣幇鏈?Qwen3.5 璺緞鐨勫叧绯?

鐜版湁寮曟搸瀹炵幇 `Qwen3_5ForCausalLM` / `Qwen3_5MoeForCausalLM`锛屽叾 35B-A3B 瀹炰緥鐨勫嚑浣曚笌 Qwen4 涓诲共鍑犱箮涓€鑷达紙`docs/maintainer/qwen3_5-model.md:26-72`锛夛細hidden 2048銆?0 灞傘€?0 鍏ㄦ敞鎰忓姏/30 GDN銆?56 涓撳 top-8銆佽矾鐢?鍏变韩瀹?512銆佽瘝琛?248320銆佽瑙夊鍚屽嚑浣曘€?*閫愬眰鐨?GDN 涓?MoE 鏁板鍙互鍘熸牱澶嶇敤**锛屽寘鎷細

- GDN 鐨?`in_proj_qkv/z/a/b`銆乨epthwise `conv1d`銆乣A_log`/`dt_bias`銆乧hunked-prefill + recurrent-decode 鐨勬媶鍒嗕笌鐘舵€佸竷灞€锛坄src/ops/linear_attention/gated_delta_net`锛宍docs/maintainer/qwen3_5-model.md:180-222`锛夛紱
- MoE 鐨?softmax 璺敱銆乼op-8 褰掍竴鍖栥€佸叡浜笓瀹朵笌 `sigmoid(shared_gate)`锛坄src/ops/sparse_moe/*`锛夛紱
- embedding / lm_head / 瑙嗚濉?/ prefill-decode 妗嗘灦 / 鍒嗛〉 KV / CUDA Graph / 浜嬪姟涓庡帇鍔涙窐姹般€?

鐪熸涓嶅悓鐨勬槸鍥涗欢浜嬶紝鎸夊"鑳藉惁璺戣捣鏉?鐨勫奖鍝嶆帓搴忥細

| # | 宸紓 | 褰卞搷 | 鐜扮姸璇佹嵁 |
|---|---|---|---|
| G1 | 鏂版灦鏋勫悕涓?config 閿?| 鍔犺浇闃舵鐩存帴鎷掔粷 | `src/models/qwen3_5/config.cpp:40-46,162-163`锛沗src/models/registry.cpp:8-27` |
| G2 | 鍥涙祦娈嬪樊锛圚yper-Connection锛?| 姣忓眰閮借锛岀己浜嗘暟鍊煎叏閿?| `src/models/qwen3_5/execution/text.cpp:1089-1132` 鍙仛 2048 瀹?`residual_add` |
| G3 | PLE锛?0.5B 琛岃〃 + 闂ㄦ帶鍗风Н锛?| 绗?2 灞傛畫宸紝缂轰簡鏁板€煎叏閿?| 浠撳簱鏃?`ple_`/`ngram` 鏉冮噸瑙掕壊锛屾棤涓绘満椹荤暀鏉冮噸璺緞 |
| G4 | QSA + indexer 鍧楃█鐤忔敞鎰忓姏 | 10 灞傛敞鎰忓姏璇箟涓嶅悓 | `include/ninfer/ops/softmax_attention.h:118-124` 鍙帴鍙?`[0, position]` 杩炵画鍙鍒?|
| G5 | RMSNorm `(1+w)`銆丟DN 闂?sigmoid | 閫愬厓绱犺涔夊亸宸?| `include/ninfer/ops/gated_rmsnorm.h`锛堜粎 SiLU銆佹棤鍗曚綅鍋忕Щ锛夛紱`src/ops/rmsnorm/*` 鏃犲亸绉诲彉浣?|
| G6 | MTP 缁撴瀯锛堜袱涓嫭绔嬫姇褰?+ QSA + HC锛?| 鎶曟満瑙ｇ爜鏁存涓嶅彲鐢?| `src/models/qwen3_5/load/mtp.cpp:8-12`锛沗execution/text.cpp:283-559` |
| G7 | 1M 涓婁笅鏂?| 浜у搧鑳藉姏杈圭晫 | `include/ninfer/types.h:196` 榛樿 2048锛沗startup.cpp:814-825` 鍙?artifact 浣嶇疆瀹归噺绾︽潫 |
| G8 | 杞崲鍣ㄥ紶閲忔槧灏?| 鏃犳硶浜у嚭 `.ninfer` | `tools/convert/qwen3_5.py:20-25,74-82,1131-1132`锛堝墠缂€涓庢灦鏋勭櫧鍚嶅崟纭紪鐮侊級 |
| G9 | tokenizer 璧勬簮褰㈡€?| 宸插熀鏈В鍐筹紝瑙?搂3 | `src/models/qwen3_5/frontend/tokenizer.cpp:30-73` |

---

## 3. 鍓嶇锛氬凡缁忛獙璇侊紝鍙墿涓変釜灏忓姩浣?

杩欓儴鍒嗘槸鏈鍒嗘瀽閲屽敮涓€鍋氫簡瀹炴祴姣斿鐨勫湴鏂癸紝缁撹鍙洿鎺ョ敤浜庡疄鐜般€?

**tokenizer 鏁版嵁涓€鑷淬€?* 浠撳簱闅忔ā鍨嬫彁渚?`tokenizer-compat/tokenizer.json`锛圔PE锛寁ocab 248044锛宮erges 247587锛?3 涓?added tokens锛夈€傜敤 `tiktoken` 鍙傝€冨疄鐜帮紙`encoding_qwen4.py` 鐨?`tokenize_segment`锛宍tiktoken.model` + `pretokenize_regex`锛夊姣旓紝鍦?31 鏉¤鐩栬嫳鏂囥€佷腑鏂囥€佷唬鐮併€佹暟瀛椼€佺┖鐧姐€佽〃鎯呫€佸叏瑙掔殑鏍锋湰锛屼互鍙婃ā鍨?README 涓庝粨搴?README 鍚?20KB 鏂囨湰涓婏紝**token id 瀹屽叏涓€鑷?*锛坄ignore_merges` 鐪?鍋囬兘涓€鏍凤級銆備篃灏辨槸璇?`README-tokenizer.md` 閭ｅ彞"compat tokenizer 涓嶈兘澶嶇幇鐩稿悓 token id"骞朵笉閫傜敤浜庣函鏂囨湰缂栫爜锛屽樊寮傚彧鍑虹幇鍦ㄦā鏉垮眰銆?

**chat template 鏂囨湰涓€鑷达紙宸ュ叿璋冪敤闄ゅ锛夈€?* 鎶?`tokenizer-compat/chat_template.jinja` 娓叉煋缁撴灉涓?`Qwen4ChatEncoder.render_tokens` 瀵规瘮锛氱畝鍗曞璇濄€乻ystem銆佸杞€佸甫 reasoning_content銆佸伐鍏疯皟鐢ㄧ粨鏋滀簲绉嶅満鏅紝鏂囨湰涓?token id **瀹屽叏鐩稿悓**锛涘敮涓€鐨勫樊寮傛槸宸ュ叿瀹氫箟 JSON 鐨勯敭搴忥紙妯℃澘鐢?`sort_keys=True` 杈撳嚭锛屽弬鑰冨疄鐜版寜 `type, function{name, description, parameters}` 鐨勮鑼冮『搴忚緭鍑猴級锛屾枃鏈笌 token 鏁扮浉鍚屼絾 id 搴忓垪涓嶅悓锛坄out/qwen4-35b-a3b/chatcmp.py` 鐨勮緭鍑猴細`tools` 鍦烘櫙棣栧樊鍦?token 51锛夈€?

涓変釜钀藉湴鍔ㄤ綔锛?

1. **tokenizer.json 闇€瑕佹妸 `model.ignore_merges` 鏀规垚 `false`**鈥斺€斿紩鎿庢樉寮忔嫆缁?`true`锛坄tokenizer.cpp:72`锛夛紝鑰岃繖涓爣蹇椾笉褰卞搷缂栫爜缁撴灉锛堝凡瀹炴祴锛夈€傚湪杞崲鍣ㄥ啓璧勬簮鏃舵敼涓€浣嶅嵆鍙紝鍚屾椂淇濈暀 248044 鐨?vocab 涓?33 涓?added tokens锛屾弧瓒?`frontend.cpp:185-194` 瀵?`pad_token`/`added_tokens_decoder` 鐨勮姹傘€?
2. **妯℃澘瑕佸幓鎺?`{% generation %}` / `{% endgeneration %}`**锛坄compat_chat_template.jinja:207,213`锛孒F 涓撶敤鏍囩锛屽紩鎿庣殑 Jinja 瑙ｆ瀽鍣ㄤ細鎶?`unknown tag`锛夈€傝繖涓や釜鏍囩鍙爣璁板彲璁粌鍖洪棿锛屽垹闄や笉鏀瑰彉娓叉煋鏂囨湰銆?
3. **宸ュ叿瀹氫箟鐢辨湇鍔＄瑙勮寖鍖栧悗鍐嶈繘妯℃澘**锛屾寜 `type, function{name, description, parameters}` 椤哄簭杈撳嚭锛屼笌鍙傝€冪紪鐮佸櫒閫愬瓧鑺傚榻愶紱鍚﹀垯宸ュ叿鍦烘櫙鐨?prompt 涓庤缁冨垎甯冨瓨鍦ㄩ敭搴忓亸宸€?

鍙﹀娉ㄦ剰 `reasoning_effort` 鐨勫彇鍊奸泦鍙樹簡锛歈wen4 鍙帴鍙?`off/low/high/xhigh`锛堟ā鏉?`:99-100`锛岀紪鐮佸櫒 `SUPPORTED_REASONING_EFFORTS`锛夛紝鑰屽紩鎿庣洰鍓嶆牎楠?`none/minimal/low/medium/high/xhigh/max` 骞跺湪 `none` 鏃跺己鍒跺叧鎬濊€冿紙`src/models/qwen3_5/frontend/chat_template.cpp:65-96`锛夈€傝繖鏄澶栧弬鏁板绾︾殑鏀剁缉锛岄渶瑕佸湪浜у搧灞傚喅瀹氭槧灏勶紙渚嬪 `none鈫抩ff`銆乣minimal/medium鈫抣ow|high`銆乣max鈫抶high`锛夈€?

---

## 4. 缂哄彛閫愰」鍒嗘瀽

### G1 鏋舵瀯娉ㄥ唽涓庨厤缃В鏋愶紙灏忥級

- `config.cpp` 瑕佹眰 `architectures` 鍗曞厓绱犱笖鍙 `Qwen3_5*`锛屾寜 `full_attention`/`linear_attention` 瑙ｉ噴 `layer_types`锛宍VisionConfig` 鍙 `qwen3_5_vision`/`qwen3_5_moe_vision`锛孧TP 鏋舵瀯鍚嶅繀椤荤瓑浜庣洰鏍囷紙`config.cpp:231-240,433-437`锛夈€?
- Qwen4 鐨?`layer_types` 鍚屾牱鏄繖涓や釜瀛楃涓诧紝MoE/瑙嗚瀛楁鍚屽悕锛屾墍浠?*涓讳綋瑙ｆ瀽閫昏緫鍙鐢?*锛涢渶瑕佹柊澧炵殑鏄細`qwen4_moe` 鍒嗘敮銆乣hc_count`/`hc_lowrank`銆乣indexer_*`/`index_group_size`锛? `indexer_compress_ratio`锛夈€丳LE 鐨?7 涓敭锛堝惈 `ple_layer_ids` 鐨?1-based鈫?-based 杞崲涓?鍙厑璁稿嚭鐜板湪 linear 灞?鐨勬牎楠岋級銆乣output_gate_type`銆乣rmsnorm_unit_offset` 杩欑被娲剧敓鏍囧織銆?
- 鍚屾椂瑕佸姞 `ModelArchitecture` 鏋氫妇鍊笺€乣architecture_name`銆丆Make 婧愭竻鍗曘€乣src/artifact/schema.cpp:250,278` 鐨勭粍浠舵牎楠岋紙鏂囨湰缁勪欢蹇呴渶銆佸彧鏈夋枃鏈彲澹版槑 `proposal`锛夈€?

瑙勬ā鐨勫垽鏂緷鎹細鐜版湁 `Qwen3_5MoeForCausalLM` 宸茶鐩?35B-A3B 鐨勫叏閮ㄥ嚑浣曪紝杩欎竴椤规槸"澶嶅埗涓€浠芥ā鍨嬬洰褰?+ 鏀归厤缃В閲?锛屼笉鏄柊妯″瀷妗嗘灦銆?

### G2 鍥涙祦娈嬪樊锛圚yper-Connection锛夛紙涓亸澶э紝浣嗘暟瀛﹀緢杞伙級

鍙傝€冨疄鐜帮紙`modeling_qwen4_moe.py:1491-1519,1537-1572`锛夛細

```
hyper_normed = rmsnorm_grouped(x, hc_norm, group=2048)          # 8192 瀹?
in_w  = sigmoid(up(silu(down(hyper_normed) / 4)))               # 8192鈫?56鈫?192
mixed = mean(in_w.view(4,2048) * hyper_normed.view(4,2048))      # 2048 瀹?
inj_w = 2 * sigmoid(block_inject_weight(hyper_normed) / 4)       # 姣?token 4 涓爣閲?
... 瀛愬眰杈撳嚭 out (2048) ...
x = x + (out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)    # 2048 鈫?8192
```

瑕佺偣锛氭暟瀛︿笂鍙槸涓ゆ 2048鈫?096 鐨勯棬鎺?+ 涓€娆″绉敞鍏ワ紝**娌℃湁鏂扮殑鐭╅樀涔樻硶闅剧偣**锛涢毦鐐瑰湪浜庢畫宸搴︿粠 2048 鍙樻垚 8192锛岀壍鍔ㄨ鍒掑櫒銆亀orkspace 灏哄涓庢墍鏈夊舰鐘舵柇瑷€锛?

- `execution/workspace.h:40,155-162`锛坄packed_input` = 2路hidden锛夈€乣startup.cpp:159,249,260,438-763` 鐢?`dimension(config.hidden_size)` 瑙勫垝锛沗execution/text.cpp:440,563,603,733,810`銆乣decode.cpp:162`銆乣prefill.cpp:145` 閮芥湁 `require_tensor_shape(hidden, {dim, T})` 鏂█锛?
- 涓や釜纭紪鐮?5120 瀹斤細`include/ninfer/ops/dspine.h:23`銆乣include/ninfer/ops/context_kv_materialize.h:38`锛?
- `StateImage` 鐨?`hidden` 妲藉彧鏈?1 token 瀹斤紙`state_image.h:26-30`锛夛紝涓嶉渶瑕佹墿锛圚C 鐘舵€佹槸姣?token 鐨勶紝涓嶈繘 StateImage锛夈€?

寤鸿瀹炵幇鏂瑰紡锛氭妸"娴?褰撴垚 8192 瀹界殑鏅€氬紶閲忥紝鍦ㄥ眰鍐呰鍥句笂鍋?4脳(2048) 鐨?reshape锛涙敞鎰忓姏/MoE 鍚?`mixed`锛?048锛夛紝杈撳嚭鍚庣珛鍒诲绉敞鍏ュ洖 8192銆傝繖鏍锋柊澧炵殑 kernel 鍙湁锛氬垎缁?RMSNorm锛坓roup=2048锛屽甫 `(1+w)`锛夈€乣8192鈫?56` 鐨勪笅鎶曞奖銆乣silu`銆乣256鈫?192` 鐨勪笂鎶曞奖 + sigmoid銆乣(4,2048)` 鍔犳潈骞冲潎銆佸绉敞鍏?鍔犮€傚叏閮ㄦ槸鐜版湁 `linear`/`rmsnorm`/`silu_mul` 鐨勭粍鍚堬紝鍙互澶嶇敤澶ч儴鍒?op锛屾柊澧炵害 4 涓畻瀛愩€?

### G3 PLE锛堜腑鍋忓ぇ锛?

鍙傝€冨疄鐜帮紙`modeling_qwen4_moe.py:796-990`锛夊凡鏍稿锛?

- `ngram_heads = (ngram_size-1)*heads_per_ngram = 16`锛屾瘡澶村 `ple_embed_dim/16 = 128`锛?
- 姣忎釜澶寸殑璇嶈〃澶у皬鏄?`ngram_vocab_size_base-1` 涔嬪悗鐨勮繛缁礌鏁帮紝`ngram_heads_offsets` 涓虹疮绉亸绉伙紝鎬婚噺鍚戜笂鍙栨暣鍒?`make_ngram_vocab_size_divisible_by`锛?
- 鍝堝笇锛氬闃舵暟 `n鈭坽2,3}`锛宍mixed = XOR_p (shifted_token[p] * layer_multipliers[p])`锛宍ids = mixed % head_vocab + head_offset`锛屽悓涓€闃剁殑 8 涓ご鎷兼垚 16 涓?id锛屽啀浠?`ngram_embedding` 鍙?16脳128 鎷兼垚 2048锛?
- `shifted_token` 閬?eos 褰掗浂銆佸簭鍒楄竟鐣岄噸缃紝闇€瑕?2 涓?token 鐨勫巻鍙茬姸鎬侊紙conv 鐘舵€佹Ы 2锛夛紱
- 灞傚唴锛歚key=norm_key(key_proj(emb))`銆乣query=norm_query(hidden)`锛屾寜 4 缁勬眰鍐呯Н/sqrt(2048)锛宍gate=sqrt(|g|)*sign(g)`锛宍gated=sigmoid(gate)*value`锛屽啀鍙犱竴灞?depthwise `conv1d(kernel 4, dilation 3)`锛堢姸鎬侀暱 9锛夈€?

钀藉湴闅剧偣涓嶅湪鏁板锛岃€屽湪**鏁版嵁瑙勬ā**锛?0.48B 琛屻€?1GB BF16銆?2GB 鍗℃斁涓嶈繘鏄惧瓨锛坬4 涓诲共 19.3GB + PLE q4 10.9GB + KV/workspace 宸茶秴锛夛紝鎵€浠?PLE 蹇呴』璧?涓绘満椹荤暀 + 姣?token gather"锛?

- 寮曟搸宸叉湁涓绘満椹荤暀鐨勭绾夸絾**浠庢湭鐢ㄤ簬鏉冮噸**锛歚artifact::Residency::Host`锛坄src/artifact/binder.h:13`锛宍binder.cpp:35-63`锛宍views.cpp:14-16`锛夛紝鐩墠鍙湁 `proposal/indexed` 鐨?INT32 鏄犲皠鐢ㄨ繃锛坄load/text.cpp:196-207`锛夛紱娌℃湁浠庝富鏈鸿〃鎸?id 鍙栬鐨?kernel銆?
- 闇€瑕佹柊澧烇細涓绘満椹荤暀澶у弬鏁?+ 姣?token 32 涓?id 鐨?gather锛?6 琛?脳 128 脳 2B = 4KB/token锛孭CIe 甯﹀鍙拷鐣ワ級+ 鍝堝笇锛堝彲鍦ㄤ富鏈虹畻锛宲refill 姣忓潡 2048 token 脳 32 娆℃暣鏁拌繍绠椾篃寰堜究瀹滐級+ conv 鐘舵€?+ 閰嶇疆銆?

杩欏潡鐨勫伐绋嬮噺涓昏鍦ㄨ浆鎹㈠櫒锛?28 涓垎鐗囥€佽鏀寔鎸夎娴佸紡鍐欏叆涓?q4/q8 鎵撳寘锛変笌璧勬簮鐢熷懡鍛ㄦ湡锛屼笉鍦?kernel銆?

### G4 QSA + indexer锛堝ぇ锛屼絾鏈変竴鏉″緢濂界殑鎹峰緞锛?

鍙傝€冨疄鐜扮殑娉ㄦ剰鍔涳紙`modeling_qwen4_moe.py:1399-1488`锛夛細`q_proj` 杈撳嚭 `16脳256脳2`锛宑hunk 鎴?query 涓?gate锛宍q_norm/k_norm` 浣滅敤浜?256 缁达紝RoPE 涔嬪悗鍐欏叆鏅€?KV 缂撳瓨锛沬ndexer 鍙︾畻鍘嬬缉閿紙4 token 涓€缁勫彇鍧囧€硷紝鍐?`k_layernorm` + 缁勯 RoPE锛夊苟绱鎵撳垎锛宍select_compression_indices` 閫夊嚭 512 缁?鈫?灞曞紑涓?2048 涓?token 浣嶇疆 + 褰撳墠缁勭殑灏惧反锛屾渶鍚庣敤杩欎釜鎺╃爜瀵?*鍘熷 K/V** 鍋氭敞鎰忓姏銆備篃灏辨槸璇达細

- KV 缂撳瓨浠嶆槸"姣?token 姣忓眰 K/V 鍚?256 缁?锛屽彧鏄彧鏈?10 灞傛湁锛涢澶栫殑 indexer 鐘舵€佹槸姣?4 token 涓€涓?128 缁村帇缂╅敭锛堚増128-256B/token锛夈€?
- 绋€鐤忔敹鐩婃潵鑷?鍙壂 2048 涓?key"锛屼笉鏉ヨ嚜鎹㈠瓨鍌ㄦ牸寮忥紝鎵€浠?*涓嶉渶瑕佹柊鐨勫垎椤靛竷灞€**锛屽彧瑕佷竴涓?鎸?token 鎺╃爜鐨勬敞鎰忓姏"鍙樹綋 + 涓€涓?indexer 骞抽潰銆?

鍏抽敭鎹峰緞锛堝凡浠庡弬鑰冨疄鐜版牳瀵癸級锛氬綋搴忓垪闀垮害 鈮?2048 鏃讹紝鎵€鏈夊畬鏁寸粍閮戒細琚€変腑銆佸熬宸磋ˉ榻愬綋鍓嶇粍锛?*鍧楃█鐤忔敞鎰忓姏鎭板ソ绛変簬鏅€氬洜鏋滄敞鎰忓姏**锛坄select_compression_indices` 鐨?`complete_groups = query_counts // 4`銆乣group_budget = 2048/4 = 512`锛夈€傚洜姝わ細

1. 绗竴闃舵鍙互鍙疄鐜?QSA = 2 KV head銆乭ead_dim 256 鐨勬櫘閫氬洜鏋滄敞鎰忓姏"锛屼笂涓嬫枃闄愬埗鍦?2048锛屾暟鍊间笌鐪熸ā鍨嬪畬鍏ㄤ竴鑷达紱鍙互鐩存帴鎷跨幇鏈?dense 鍥犳灉 kernel 瀵圭収楠岃瘉銆?
2. 绗簩闃舵鍐嶅仛 indexer 鎵撳垎 + top-k + 鎺╃爜娉ㄦ剰鍔涳紝鎶婁笂涓嬫枃鏀惧紑鍒?128k/262k銆?

杩欏ぇ骞呴檷浣庝簡"鍏堣窇璧锋潵"鐨勯闄╋紝涔熻楠岃瘉鏈変簡鐙珛鐨勬暟瀛?oracle锛堚墹2048 鏃朵袱濂楀疄鐜板繀椤婚€愪綅涓€鑷达級銆?

闇€瑕佹柊澧炵殑鑳藉姏锛歩ndexer 鐨?`linear_topk`锛堝紩鎿庡凡鏈夎矾鐢卞櫒鐢ㄧ殑 top-k锛屽彲鏀归€犳垨澶嶇敤锛夈€佸帇缂╅敭骞抽潰锛堟寜缁勫瓨鍌ㄣ€佸甫缁勫唴鍧囧€间笌缁勯 RoPE锛夈€佹帺鐮佹敞鎰忓姏鍙樹綋銆佷互鍙?planner 瀵?姣忓眰 2048 key 涓婇檺"鐨勫閲忎及璁°€傜幇鏈?`include/ninfer/ops/softmax_attention.h:118-131` 鍙帴鍙楄繛缁?`[0, position]` 鍙鍒楋紝杩欐槸鏄庣‘瑕佹敼鐨勬帴鍙ｃ€?

### G5 RMSNorm 璇箟涓?GDN 闂紙灏忥級

- 鏂囨湰渚ф墍鏈?`Qwen4MoeTextRMSNorm` 鏉冮噸闆跺垵濮嬪寲銆佸墠鍚?`x*(1+w)`锛坄modeling_qwen4_moe.py:76-96`锛夛紱寮曟搸鐨?`rmsnorm`/`rmsnorm_rope` 鍙仛 `w*x`銆備袱绉嶅仛娉曪細kernel 鍔犲崟浣嶅亸绉伙紙绮剧‘銆佷笉鏀瑰瓨鍌級锛屾垨杞崲鏃舵妸 `1+w` 鎶樿繘鏉冮噸锛堢渷 kernel锛屼絾 bf16 鏈?1ulp 绮惧害鎹熷け锛夈€傚缓璁墠鑰咃紝鎴愭湰鏄竴涓ā鏉垮弬鏁般€?
- GDN 鐨勮緭鍑哄綊涓€鍖栨槸 `Qwen4MoeTextRMSNormGated`锛氭潈閲嶄负 ones銆佹棤鍗曚綅鍋忕Щ锛岄棬鎺ф縺娲诲彇鑷?`output_gate_type`锛孮wen4 涓?**sigmoid**锛圦wen3.5 鏄?SiLU锛夈€傚紩鎿?`include/ninfer/ops/gated_rmsnorm.h` 鍙湁 SiLU 鐗堟湰锛岄渶瑕佸姞涓€涓縺娲绘ā寮忥紙鎴栫浜屼釜 op锛夛紝骞惰 artifact 璁板綍璇ラ€夋嫨銆?

### G6 MTP锛堜腑锛?

Qwen4 鐨?MTP 涓庡紩鎿庣幇鏈夊疄鐜扮粨鏋勪笉鍚岋紙`load/mtp.cpp:8-12` vs 鍙傝€冨疄鐜帮級锛氫袱涓嫭绔嬫姇褰?`fc_embedding [2048,2048]`銆乣fc_hidden [2048,2048]`锛屼袱涓?pre-norm锛屼竴涓甫 indexer 鐨?QSA 灞傦紙`mtp.layers.0.self_attn.indexer.*` 鍦?checkpoint 閲屽瓨鍦級锛岃嚜甯?HC mixer锛岃緭鍑?3 涓?draft銆傝惤鍦伴『搴忓簲鏀惧湪 QSA/HC 涔嬪悗锛屽洜涓?MTP 灞傛湰韬氨鏄?QSA+MoE+HC 鐨勭粍鍚堛€?

### G7 1M 涓婁笅鏂囷紙涓紝浜у搧鍐崇瓥锛?

寮曟搸褰撳墠瀹归噺鐢?artifact 鐨?`max_position_embeddings` 涓?KV 椤垫暟鍏卞悓鍐冲畾锛坄startup.cpp:814-852`锛夛紝宸蹭氦浠?262144銆俀wen4 瑕?1M锛岄渶瑕侊細

- KV 棰勭畻锛?0 灞?脳 2 KV head 脳 256 缁?= 1024 鍊?token/layer锛汢F16 20.5KB/token锛?M=20.5GB锛夈€丗P8-row256 10.3KB锛?0.3GB锛夈€両NT8-G64 10.6KB銆?2GB 鍗″湪 1M 鏃跺彧鍓?~2GB 浣欓噺锛坬4 涓诲共 19.3GB + PLE 0锛堜富鏈猴級+ workspace 3GB锛夛紝**蹇呴』 FP8/INT8 涓斿亸绱?*锛泂m_89 涓嶆敮鎸?NVFP4锛坄src/ops/nvfp4_sm86_stubs.cpp:18,22` 鐩存帴鎶?`requires an sm_120a GPU`锛夈€?
- QSA 绋€鐤?gather 鐨?KV 瀛樺偍鏀寔锛坄src/ops/kernel/sparse_attention_quant.cuh`銆乣sparse_attention_rot64.cuh`銆乣ops/wrapper/sparse_attention.cpp`锛夛細**涔濇。鍦?4080 SUPER 涓婂叏閮ㄦ帴绾?*锛屽叾涓?bf16銆乫p8銆乮nt8銆乺k8v4銆乺k4v4銆乺k4v4-e8銆乺k2v4-e8 宸茬鍒扮鏍稿锛堣涓嬭锛夛紱nvfp4銆乲8v4 浠ｇ爜瀹屾暣浣嗗彈 sm_120a 闂ㄦ闄愬埗锛宍--kv-dtype` 浼氭槑纭嫆缁濄€傛棆杞鏃忕殑鏍瑰洜宸蹭慨锛?*V 蹇呴』鍦?H64 鍩熷唴绱姞**鈥斺€旂紦瀛樿鐨?V 淇濇寔鍦ㄦ棆杞煙锛堜笉鍐嶉€愯鍙嶆棆杞級锛宑hunk 鍐呯殑 V 鍏堟棆杞啀绱姞锛岀粨鏋滃湪鍐欏洖鍓嶇粺涓€鏃嬭浆涓€娆★紱鏃╂湡鐗堟湰鎶婄紦瀛樿鍙嶆棆杞€乧hunk 琛屼繚鎸佽嚜鐒讹紝瀵艰嚧涓や釜鍩熸贩鍔狅紝>2048 token 鏃惰緭鍑洪敊璇紙2401 token锛歳k8v4/rk4v4 鏇句负 109780銆丒8 涓?16锛夈€?
- 4080 SUPER锛坰m_89锛夌鍒扮鏍稿锛堝悓涓€鎻愮ず璇嶃€佽椽蹇冦€乣--no-cuda-graph`锛夛細2401 token 鈫?涓冩。棣?token 鍏ㄤ负 **561**锛?001 token 鈫?鍏ㄩ儴 **561 3841**锛?002 token锛堣法 6 涓?prefill chunk锛宒ecode 璧扮█鐤?gather锛夆啋 涓冩。瀹屾暣 8-token 搴忓垪涓€鑷?`561 3841 13477 37550 33075 888 279 15217`锛?082 token 涓?2581 token 鐨?4-token 搴忓垪涔熷畬鍏ㄤ竴鑷淬€?041 token锛堢函绋犲瘑璺緞锛夊彧鏈?rk8v4 鐨勫墠涓や釜 token 鍑虹幇杩戜技骞跺垪缈昏浆锛?6 13 鈫?闅忓悗鍥炲埌 561 3841 鈥︼級锛宨nt8/fp8/rk4v4/rk4v4-e8/rk2v4-e8 涓?bf16 瀹屽叏涓€鑷达紱杩欎笌 P3 璁板綍鐨?bf16/fp32 杩戜技骞跺垪缈昏浆鍚岀被锛屽睘閲忓寲鍣０鑰岄潪鎺ョ嚎閿欒銆侹V payload 闅忔。浣嶄笅闄嶏紙bf16 20 KB/token 鈫?int8/fp8 10.3 KB 鈫?rk8v4 8 KB 鈫?rk4v4 5.4 KB 鈫?rk2v4-e8 4.2 KB锛夛紝GQA 12/2 澶撮厤缃笅 6k token 绾?160 MiB 鈫?82.5 MiB銆俙rk4v4-e8`/`rk2v4-e8` 鐨?E8 鍦嗘煴鐮佹湰鍙傝€?`UDPSendToFailed/ninfer-4090` 鐨?`feat/rtx-4090-sm89-native`锛坄e8_root_codec.cuh`锛夛紝瑙ｇ爜宸叉帴鍏?`sparse_attention_rot64.cuh`銆?
- 鍥犳寤鸿鍏堜氦浠?128k/262k锛屾妸 1M 浣滀负鍚庣画椤癸紝骞朵笖闇€瑕?KV 婧㈠嚭鍒颁富鏈?锛堝凡鏈?`HostKVExtentStore`锛宍program/storage/host_kv_store.h`锛屼絾 PCIe 甯﹀浼氫富瀵奸暱涓婁笅鏂囪В鐮侊級銆?

### G8 杞崲鍣紙涓級

- 婧愮爜鍚嶆槧灏勶細`model.language_model.*`銆乣mtp.*`銆乣model.visual.*`锛堣瑙夊悓鍚嶅彲鐩存帴澶嶇敤锛夛紱MoE 鏄?3D 铻嶅悎寮犻噺 `[256,1024,2048]`/`[256,2048,512]`锛岃浆鎹㈠櫒宸叉湁鎸夊厓绱犲亸绉诲垏鍒嗙殑鍏堜緥锛坄qwen3_5.py:750-762`锛夛紝浣嗚緭鍑哄竷灞€瑕佹媶鎴愬紩鎿庣殑 per-expert 褰㈠紡锛坄load/text.cpp:60-81`锛夈€?
- 鏂板瑙掕壊锛歚ple/*`锛?28 涓垎鐗?+ `layer_multipliers`/`offsets`/`vocab_sizes` 杩欏嚑涓?I64 灏忓紶閲忥級銆乣hyper/*`锛堟瘡灞備袱涓?HC 鐨?4 涓紶閲?+ 鍏ㄥ眬 mixer + MTP mixer锛夈€乣indexer/*`锛坄index_qk_proj`銆佷袱涓?layernorm銆佸帇缂╅敭鐩稿叧锛夈€?
- 璧勬簮渚э細鍐?`tokenizer.json`锛堟敼 `ignore_merges`锛夈€乣chat_template.jinja`锛堝幓 generation 鏍囩锛夈€乣generation_config.json`銆乣preprocessor_config.json`銆?
- 涓婃父 113GB 鐨勬祦寮忚鍙栨病鏈夐棶棰橈紙`tools/convert/sources/safetensors.py:115-155` 绮剧‘ range 璇诲彇銆? fd LRU銆侀〉缂撳瓨涓㈠純锛沗rows_per_chunk` 榛樿 512锛涘啓鍑鸿秴杩?32GB 鑷姩鍒嗗嵎 `writer.py:28,50-75`锛夈€?

### G9 tokenizer / 妯℃澘

瑙?搂3銆傝繖涓€椤瑰伐浣滈噺鏈€灏忥紙鍗婂ぉ鍒颁竴澶╋級锛屼絾蹇呴』鍦ㄧ涓€鐗堣浆鎹㈤噷灏卞仛瀵癸紝鍚﹀垯鎵€鏈?prompt 閮藉亸銆?

---

## 5. 鏄惧瓨涓庝笂涓嬫枃棰勭畻锛?2GB / 16GB锛?

| 缁勫悎 | 鏉冮噸 | KV锛?M / 262k / 128k锛?| workspace+婵€娲?| 鍚堣锛?M / 262k锛?| 缁撹 |
|---|---|---|---|---|---|
| q4 涓诲共 + PLE 涓绘満 q4 + FP8 KV | 19.3GB | 10.3 / 2.7 / 1.3GB | ~3GB | 32.6 / 25.0GB | 1M 鍒氬ソ瓒婄晫锛?62k 鑸掗€?|
| q4 涓诲共 + PLE 涓绘満 q8 + FP8 KV | 19.3GB | 10.3 | 3GB | 32.6 | 鍚屼笂锛屼富鏈轰晶 21.8GB |
| q5 涓诲共 + PLE 涓绘満 q5 + FP8 KV | 23.9GB | 10.3 | 3GB | 37.2 | 1M 涓嶅彲琛岋紝128k 鍙 |
| q8 涓诲共 + PLE 涓绘満 q8 + FP8 KV | 38.6GB | 10.3 | 3GB | 52 | 瓒呭嚭 32GB锛屼笉鍙 |
| 16GB 鍗?+ q4 涓诲共 | 19.3GB | 鈥?| 鈥?| 22.6 | 瑁呬笉涓嬶紝涓嶆敮鎸?|

涓绘満渚э細PLE 41GB BF16 鍦?63.8GB 鍐呭瓨涓婂亸绱э紙杩樿椤电紦瀛?绯荤粺锛夛紝q8 21.8GB 鎴?q4 10.9GB 鏇寸幇瀹烇紱杞崲鏃?113GB BF16 婧愭枃浠堕潬娴佸紡璇诲彇锛屼笉闇€瑕佸叏閲忛┗鐣欍€?

---

## 6. 楠岃瘉绛栫暐

娌℃湁 113GB 鐨勬樉瀛?鍐呭瓨鍋?BF16 绔埌绔鐓э紝杩欐槸鏈ā鍨嬫渶鐜板疄鐨勯獙璇佺害鏉熴€傚彲琛岀殑鍒嗗眰锛?

1. **Op 绾?*锛氭瘡涓柊绠楀瓙锛堝垎缁?RMSNorm銆丠C 娣峰悎/娉ㄥ叆銆丳LE 鍝堝笇涓?gather銆乮ndexer 鎵撳垎銆佹帺鐮佹敞鎰忓姏锛夌敤 naive FP32/FP64 oracle 瀵圭収锛屽舰鐘跺彇鐪熷疄鍊硷紙2048/8192/256/128/4锛夈€?
2. **鍚堟垚 checkpoint**锛氱敤鍙傝€冨疄鐜伴殢鏈哄垵濮嬪寲涓€涓瀬灏忛厤缃紙濡?4 灞傘€乭idden 64銆? 涓撳銆乭c_count 4銆乶gram_size 3銆佸皬 PLE 璇嶈〃锛夛紝瀵煎嚭涓哄悓甯冨眬鐨勫紶閲忥紝閫愬眰姣斿闅愯棌鎬併€傝繖鑳借鐩?HC 娴併€丳LE 鍝堝笇銆丵SA 閫夋嫨閫昏緫锛屾槸鍞竴鑳?閫愪綅"楠岃瘉閫夎矾/鎺╃爜璇箟鐨勫姙娉曘€?
3. **鈮?048 dense 绛変环**锛氱湡瀹?checkpoint 鍦?鈮?048 涓婁笅鏂囦笅锛孮SA 绋€鐤忓疄鐜板繀椤讳笌 dense 鍥犳灉瀹炵幇閫愪綅涓€鑷达紙瑙?G4 鐨勬嵎寰勶級锛岀洿鎺ョ敤鐜版垚 kernel 鍋氫氦鍙夐獙璇併€?
4. **绔埌绔畾鎬?*锛歲4 涓诲共 + PLE 鐨勭湡瀹炴潈閲嶏紝璺戝浐瀹?prompt 闆嗭紙涓嫳銆佷唬鐮併€佸伐鍏疯皟鐢ㄣ€佸杞€濊€冿級锛屾鏌ヨ椽蹇冭В鐮佺殑閲嶅/璇█娣锋潅/宸ュ叿 JSON 鍚堟硶鎬э紱涓庡悓灏哄鍏紑妯″瀷鐨勮緭鍑哄仛浜哄伐瀵圭収锛屼笉鍋氭暟鍊兼柇瑷€銆?
5. **鍓嶇濂戠害**锛歵okenizer/妯℃澘鐨?token id 瀵圭収娴嬭瘯搴斿浐鍖栨垚鏈粨搴撶殑娴嬭瘯澶瑰叿锛堟湰娆＄殑 `tokcmp.py` / `chatcmp.py` 鍙綔涓鸿捣鐐癸紝浣嗚鏀规垚瀵瑰浐瀹氭湡鏈?id 搴忓垪鏂█锛岄伩鍏嶄緷璧?Python 渚у簱锛夈€?

---

## 7. 鍒嗛樁娈靛缓璁?

| 闃舵 | 鍐呭 | 浜у嚭 | 浼扮畻 |
|---|---|---|---|
| P0 楠ㄦ灦 | 鏋舵瀯娉ㄥ唽銆侀厤缃В鏋愩€佽浆鎹㈠櫒婧愮爜鏄犲皠锛堝厛鍙涓诲共+瑙嗚+MTP锛屼笉鍚?PLE锛夈€乼okenizer/妯℃澘璧勬簮 | 鑳藉姞杞姐€佽兘鍋氬舰鐘舵牎楠岀殑 `.ninfer` | 3鈥? 浜烘棩 |
| P1 涓诲共鏁板€?| HC 鍥涙祦娈嬪樊銆佸綊涓€鍖?`(1+w)`銆丟DN 闂?sigmoid銆亀orkspace/planner 瀹藉害 | 40 灞傝兘鍓嶅悜锛宭ogits 褰㈢姸姝ｇ‘ | 5鈥? 浜烘棩 |
| P2 PLE | 涓绘満椹荤暀琛ㄣ€佸搱甯屻€乬ather銆乧onv 鐘舵€併€佽浆鎹㈠櫒鍒嗙墖 | 涓庡弬鑰冨疄鐜伴€愬眰涓€鑷达紙鍚堟垚 ckpt锛夛紝鐪熷疄鏉冮噸鑳藉嚭杩炶疮鏂囨湰 | 6鈥?0 浜烘棩 |
| P3 QSA锛坉ense锛?| 2 KV/256 缁村洜鏋滄敞鎰忓姏銆乮ndexer 寮犻噺灏变綅浣嗕笉鐢?| 鈮?048 涓婁笅鏂囨暟鍊间笌 dense 绛変环锛屽彲瀵硅瘽 | 4鈥? 浜烘棩 |
| P4 QSA锛堢█鐤忥級 | 鍘嬬缉閿钩闈€佹墦鍒嗐€乼op-k銆佹帺鐮佹敞鎰忓姏銆?048 key 棰勭畻 | 128k/262k 涓婁笅鏂?| 8鈥?2 浜烘棩 |
| P5 MTP | 鏂扮粨鏋勩€? draft銆佷笌鎶曟満瑙ｇ爜闆嗘垚 | 鎶曟満鍔犻€熷彲鐢?| 3鈥? 浜烘棩 |
| P6 1M | FP8/INT8 KV銆佷富鏈烘孩鍑恒€佸閲忚鍒?| 1M 鑳藉姏锛堜骇鍝佸喅绛栵級 | 3鈥? 浜烘棩 |

鎬昏绾?32鈥?1 浜烘棩锛堝崟浜猴紱涓嶅惈鎬ц兘璋冧紭涓庡洖褰掔淮鎶わ級銆侾0鈥揚2 鏄笉鍙媶鐨勬渶灏忓彲鐢ㄩ摼锛堢己浠讳竴椤规暟鍊奸兘閿欙級锛孭3 鍙苟琛屻€?

---

## 8. 椋庨櫓涓庨渶瑕佹媿鏉跨殑鐐?

1. **宸ョ▼閲忛泦涓湪涓変釜鏂伴儴浠讹紝鑰屼笉鏄?鍔犱竴涓ā鍨?**銆傚缓璁寜 P0鈥揚2 鍏堝仛"鑳借窇瀵?2k 涓婁笅鏂?锛屽啀鍐冲畾鏄惁鎶曞叆 P4锛堥暱涓婁笅鏂囷級涓?P5锛堟姇鏈猴級銆?
2. **sm_89 鐨?KV 鏍煎紡鍙楅檺**锛欶P8-row256 / INT8-G64 鍙敤锛孨VFP4 涓?K8V4 鍦?4080S 涓婄洿鎺ユ姏閿欍€?M 涓婁笅鏂囧湪 32GB 涓婁笉鍙壙璇恒€?
3. **PLE 鏄惁蹇呴』鍏ㄩ噺**锛?0.5B 琛ㄤ腑鏈夊ぇ閲忎綆棰?trigram锛岀悊璁轰笂鍙互瑁佸壀锛堟寜璇嶉/鎸夊眰锛夛紝浣嗚繖鏄ā鍨嬭涔夊彉鏇达紝闇€瑕佷骇鍝佺‘璁わ紱涓嶈鍓椂涓绘満甯﹀涓庡唴瀛樻槸涓昏绾︽潫銆?
4. **`reasoning_effort` 鍙傛暟闆嗘敹缂?*锛坄off/low/high/xhigh`锛夋槸瀵瑰濂戠害鍙樺寲锛岄渶瑕佸湪 serving 鏂囨。涓?schema 娴嬭瘯閲屽悓姝ャ€?
5. **瑙嗚濉?*锛氬紶閲忓悕涓庡嚑浣曢兘涓?Qwen3.5 涓€鑷达紝棰勬湡闆舵敼鍔紝浣嗛渶鐢ㄧ湡瀹炲浘鍍忓仛涓€娆?prefill 瀵圭収銆?
6. **Qwen4 鐨?`mtp`銆乣indexer_*`銆乣hc_*` 鍦?config 閲岄兘鏈夐粯璁ゅ€?*锛屼絾 checkpoint 鐨勫彇鍊间笌涓婃父榛樿涓嶅悓锛堜緥濡?`hc_lowrank 256` vs 320銆乣ngram_vocab_size_base 10M` vs 20M锛夛紝瀹炵幇蹇呴』浠?checkpoint 涓哄噯锛屼笉瑕佷互榛樿鍊煎仛褰㈢姸鍋囪銆?

---

## 闄勫綍 A锛歝onfig 涓?Qwen3.5 鐨勫樊寮傞敭

鏂板/涓嶅悓锛歚architectures/model_type`锛坄qwen4_moe*`锛夈€乣hc_count/hc_lowrank`銆乣indexer_budget/indexer_compress_ratio/indexer_head_dim/indexer_kv_heads/indexer_n_heads`銆乣ple_*` 7 椤广€乣output_gate_type`銆乣mtp.{hybrid,layer_types,num_hidden_layers,rope_theta,mtp_use_hidden_state_from_layer}`銆乣layer_types` 鏄惧紡 40 椤广€乣max_position_embeddings 1048576`銆乣tie_word_embeddings false`銆?
鐩稿悓锛歚hidden_size 2048`銆乣num_attention_heads 16`銆乣num_key_value_heads 2`銆乣head_dim 256`銆乣partial_rotary_factor 0.25`銆乣mrope_section [11,11,10]`銆乣num_experts 256`銆乣num_experts_per_tok 8`銆乣moe_intermediate_size 512`銆乣vocab_size 248320`銆丟DN 浜斿厓缁勩€佽瑙夊鍑犱綍銆?

## 闄勫綍 B锛氭湰娆″垎鏋愪骇鍑虹殑鑴氭湰涓庣墿鏂?

- `out/qwen4-35b-a3b/`锛歚config.json`銆乣model.safetensors.index.json`銆乣generation_config.json`銆乼okenizer 璧勬簮銆乣tiktoken.model`銆乣compat_*`锛坱okenizer.json / chat_template.jinja / tokenizer_config.json锛夈€?
- `out/qwen4-35b-a3b/inspect_names.py`锛氭寜灞傚綊绫?index 涓殑寮犻噺鍚嶏紱`read_header.py`锛歳ange 璇诲彇鍒嗙墖澶达紱`probe_shapes.py`锛氭娊鏌ュ叧閿紶閲忓舰鐘讹紱`tokcmp.py`锛歵iktoken 涓?compat tokenizer 鐨?id 瀵圭収锛沗chatcmp.py`锛氬弬鑰冪紪鐮佸櫒涓?Jinja 妯℃澘鐨勬枃鏈?id 瀵圭収锛沗download.ps1`锛歁odelScope 鍒嗙墖涓嬭浇銆?
- `D:\models\Qwen4-35B-A3B`锛?3 涓?BF16 鍒嗙墖锛堜笅杞戒腑锛岀害 113GB锛夈€?
- 鍙傝€冨疄鐜帮細`D:\TMP\qwen4_modeling.py`銆乣D:\TMP\qwen4_cfg.py`銆乣D:\TMP\ts_masking.py`锛坄transformers` 涓荤嚎鐨?`modeling_qwen4_moe.py` / `configuration_qwen4_moe.py` / `masking_utils.py`锛夈€?

## 9. P0 瀹炴柦娓呭崟锛堥鏋?+ 浣嶇疆瀹归噺璇箟锛?

### 9.1 浣嶇疆瀹归噺涓庤繍琛屽閲忚В鑰?

artifact 鐨?`max_position_embeddings` 鏄?*妯″瀷鐨勪綅缃紪鐮佸閲?*锛圦wen4 涓?1048576锛夛紝涓嶆槸杩愯鏃剁殑涓婁笅鏂囬绠楋紱鍚庤€呯敱 `EngineOptions::max_context`锛坰erve 榛樿 8192锛宍--max-context` 瑕嗙洊锛夊拰 KV 瀹归噺瑙勫垝鍐冲畾銆?

P0 闇€瑕佷繚璇佺殑涓嶅彉閲忥細

1. 杞崲鍣ㄤ繚鐣欐簮妯″瀷鐨?`max_position_embeddings = 1048576`锛屼笉寰楁寜杩愯鐩爣澶瑰埌 262144銆?
2. 鍚姩妫€鏌ュ彧瑕佹眰 `max_context 鈮?max_position_embeddings`锛屽苟涓?`kv_capacity 鈮?max_context`锛涗袱鑰呴兘涓嶅啀寮曞叆鍒殑鑰﹀悎銆?
3. 鏈嶅姟绔妸瀹為檯鐢熸晥鐨?`max_context` 濡傚疄鎶ュ憡涓?`n_ctx`銆?

P0 鍔ㄤ綔锛?

- 杞崲鍣ㄦ柇瑷€锛坄tools/convert/qwen4_moe.py` 宸插疄鐜帮級銆?
- 鍚姩娴嬭瘯锛歚ceiling=1048576` 鐨勯厤缃?+ `max_context=262144` 鑳芥甯歌鍒掑苟鎶ュ憡 `n_ctx=262144`銆?
- 鏂囨。锛歚docs/cli.md`銆乣docs/serving.md`銆乣README.md` 璇存槑"artifact 浣嶇疆瀹归噺"涓?杩愯鏃朵笂涓嬫枃"鐨勫尯鍒€?

绂佹浜嬮」锛?

- 涓嶆妸 262144 鍐欐杩?Qwen4 鐨?config 鎴?artifact銆?
- 涓嶇敤浣嶇疆瀹归噺鍒嗛厤 KV锛汯V 瀹归噺鍙湅 `max_context`銆佸苟鍙戜笌鏄惧瓨銆?

### 9.2 寮曟搸钀藉湴鏂囦欢

| 灞?| 鏂囦欢 | 鏀瑰姩 |
|---|---|---|
| 娉ㄥ唽 | `src/models/registry.h:7`銆乣registry.cpp:8-27` | `Architecture::Qwen4Moe`锛沗Qwen4MoeForConditionalGeneration` / `qwen4_moe_text` 鈫?Qwen4 |
| 鏋勫缓 | `src/models/CMakeLists.txt` | 寮曞叆 `qwen4_moe/{loading,frontend,execution,program}_sources.cmake` |
| 妯″瀷鏍?| `src/models/qwen4_moe/**` | 鏈烘澶嶅埗 `qwen3_5` 鍚庢敼鍚嶏紝鎸?Qwen4 config 鎵╁睍 |
| config | `src/models/qwen4_moe/config.{h,cpp}` | 鏂伴敭锛歚hc_count/hc_lowrank`銆乣indexer_*`锛坄index_group_size = indexer_compress_ratio`锛夈€乣ple.*`锛?-based `ple_layer_ids` 鈫?0-based锛屼粎 linear 灞傦級銆乣output_gate_type`銆乣mtp`锛涙淳鐢?`rmsnorm_unit_offset = true`銆丟DN 闂?sigmoid锛涙樉寮?40 椤?`layer_types`锛沗max_position_embeddings = 1048576` |
| load | `load/{text,mtp}.cpp` | 缁戝畾 `text/hyper/*`銆佹瘡灞?`attn_hyper/*`銆乣mlp_hyper/*`銆乣attention/indexer/*`銆乣ple/*`锛?28 涓?host 鍒嗙墖 + 閰嶇疆閲岀殑鍝堝笇琛級銆丵wen4 褰㈡€佺殑 `mtp/*`锛沗input_norm/post_attention_norm/final_norm` 鎸夊瓨鍦ㄦ€у彲閫?|
| state/program | `program/**` | StateImage 缁х画鍙瓨 GDN conv/recurrent + continuation hidden锛汯V 椤靛彧缁?10 涓?full-attention 灞?|
| 寮曟搸瀹炰緥 | `src/runtime/engine/model_instance.{h,cpp}`銆乣engine.cpp`銆乣engine_core.h` | `EngineCore<Instance>` 宸叉硾鍨嬶紱鏂板 Qwen4 instance 涓?generation/scoring 鑷傦紱`RetainedSessionSnapshot` 绛変細璇濈被鍨嬬粡 `ModelContract` 鏆撮湶 |

鏂板寮犻噺鍛藉悕锛坅rtifact 渚э紝宸蹭笌杞崲鍣ㄥ榻愶級锛?

| 瑙掕壊 | 鍚嶇О |
|---|---|
| 瓒呰繛鎺ワ紙姣忓眰涓ゅ锛?| `text/layers/N/attn_hyper/{norm [8192], in_down [256,8192], in_up [8192,256], inject [4,8192]}`銆乣mlp_hyper/...` |
| 鍏ㄥ眬娣峰悎鍣?| `text/hyper/mixer/{norm [8192], in_down [256,8192], in_up [8192,256]}`锛堟棤 inject锛?|
| 绱㈠紩鍣紙10 涓?full 灞傦級 | `text/layers/N/attention/indexer/{query [512,2048], key [128,2048], query_norm [128], key_norm [128]}` |
| PLE | `text/layers/N/ple/{key [8192,2048], value [2048,2048], norm_key [8192], norm_query [8192], norm_conv [8192], convolution [4,8192]}`銆乣text/layers/N/ple/embedding/shard_K`锛?28 涓?`[1250028,128]`锛?|
| PLE 鍝堝笇琛?| artifact config 鐨?`ple.hashing = {multipliers, offsets, vocab_sizes}`锛坅rtifact 鏃?64 浣嶅紶閲忔牸寮忥級 |
| MTP | `mtp/fc_embedding [2048,2048]`銆乣mtp/fc_hidden [2048,2048]`銆乣mtp/embedding_norm [2048]`銆乣mtp/hidden_norm [8192]`銆乣mtp/hyper/mixer/*`銆乣mtp/layers/0/*`锛圦SA + MoE + 瓒呰繛鎺ワ紝鏃?layer norm銆佹棤鏈€缁?norm锛?|

P0 杩涘害锛?

- 宸插畬鎴愶細`src/models/qwen4_moe/` 鏈烘澶嶅埗锛?09 涓枃浠舵敼鍔級骞堕殢 `build-4080s` 缂栬瘧锛涙灦鏋勬敞鍐岋紱寮曟搸鍙屽疄渚嬫帴绾匡紙`RuntimeTypes` 缁?`ModelContract` 鏆撮湶浼氳瘽绫诲瀷銆乣construct_model` 鎸?artifact 鏋舵瀯鍒嗘淳銆乣Engine::Impl` 鐨?Qwen4 generation/scoring 鑷傘€乣PreparedPrompt` 鍙岀被鍨?variant锛夛紱Qwen4 閰嶇疆瑙ｆ瀽锛圚C/indexer/PLE/闂ㄦ帶瀛楁涓庡嚑浣曟牎楠岋級锛涜浆鎹㈠櫒 `tools/convert/qwen4_moe.py` 涓?`builders.py` 鍒嗘淳锛涘墠绔祫婧愯惤鐩橈紙`ignore_merges=false`銆佸幓 `{% generation %}`锛夛紱`tools/convert/test_qwen4_moe.py` 3 渚嬮€氳繃锛涘鐪熷疄 113GB 妫€鏌ョ偣鍋氬厓鏁版嵁绾ф牎楠岋細33060 涓鑹插叏閮ㄦ寜鍚?褰㈢姸鍛戒腑锛沗ninfer_qwen4_config_test` 閫氳繃锛堝惈 `max_position_embeddings=1048576` 涓嶈澶规柇鐨勬柇瑷€锛夛紱瓒呰繛鎺ユ帴绾匡紙瀹芥畫宸?8192銆佸叆鍙?`repeat_streams`銆佹瘡灞?attn鈫抜nject鈫抦lp鈫抜nject銆佹湯灏句竴娆?`text/hyper/mixer` 鏀舵暃鍒?2048锛変笌 5 涓柊 op 鐨?FP64 oracle 娴嬭瘯閫氳繃銆?
- 杩涜涓細鐪熷疄浜х墿鍔犺浇鍐掔儫锛坄out/qwen4_35b_a3b_q4e_q8.ninfer` 宸茬敓鎴愶紙鍗曟枃浠讹級锛涘墠涓よ疆鏆撮湶鐨?`text config` 鏈煡鎴愬憳 `mtp`銆佷互鍙?鐩存帴缁戝畾鐨?1 缁村紶閲忚閰嶆柟閲忓寲鎴?q8"涓や釜闂宸蹭慨澶嶏級锛汸LE 鐨?128 涓?host 鍒嗙墖涓?host gather锛圥2b锛夈€?

### 9.3 杞崲鍣?

- 鏂版ā鍧?`tools/convert/qwen4_moe.py`锛坄builders.py` 鎸?`architectures[0]` 鍒嗘淳锛夛紝涓?`qwen3_5.py` 鍏变韩 `_Builder` 鐨?`add`/`matrix_source`/鍓嶇紑閲嶆槧灏勩€?
- `text_config()` 褰掍竴鍖栵細MRoPE 鏍￠獙銆丠C/indexer/MoE 鍑犱綍銆乣ple_layer_ids` 1-based鈫?-based銆乣output_gate_type`銆?
- 铻嶅悎涓撳鎸夊厓绱犲亸绉诲垏鍒嗭紙涓?`qwen3_5.py:750-762` 鍚屼竴鎵嬫硶锛夛紱PLE 128 鍒嗙墖鐢?`add(..., direct="bf16")` 鐩村啓锛岃秴鍑?32GB 鐢?writer 鑷姩鍒?part銆?
- 閰嶆柟 `qwen4_35b_a3b`锛坄official_recipes.py`锛夛細璺敱涓撳 q4锛?4/38/39 灞?down 鐢?q6锛屽叾浣?q5锛夈€佺瀵?indexer/shared q8銆丳LE 琛?q8銆乭ead q6銆乪mbedding q8銆佽秴杩炴帴涓?PLE 鎶曞奖 bf16銆?
- 娴嬭瘯锛歚tests/convert/test_qwen4_moe.py` 鐢ㄥ悎鎴愬皬妫€鏌ョ偣瑕嗙洊 config 褰掍竴鍖栥€侀潪娉?PLE 灞傘€佽鑹叉槧灏?褰㈢姸銆佸嵎绉浆缃€佸搱甯岃〃瑙ｇ爜銆?

### 9.4 鍓嶇

- `tokenizer.json`锛氱敱 `tokenizer-compat/tokenizer.json` 鏀瑰啓 `ignore_merges=false`锛涙鏂囧垎璇嶄笌 `tiktoken.model` 閫?token 涓€鑷达紙31 鏉¤鏂?+ 涓や唤 README 瀹炴祴 0 宸紓锛夈€?
- `chat_template.jinja`锛氬垹鎺?`{% generation %}`/`{% endgeneration %}` 涓よ锛涘伐鍏?JSON 椤哄簭宸紓鍙奖鍝?`tools` 鍦烘櫙鐨?token id锛圥4 涓€璧峰鐞嗭級銆?
- `reasoning_effort`锛氭ā鏉垮彇鍊?`{xhigh,high,low,off}`锛孋++ 渚ф妸 `none鈫抩ff`銆乣minimal/medium鈫抣ow`銆乣xhigh/max鈫抶high`銆?
- 璧勬簮锛歚generation_config.json`銆乣preprocessor_config.json`銆乣video_preprocessor_config.json` 鍘熸牱澶嶅埗銆?

### 9.5 楠屾敹

- `cmake --build build-4080s -j`锛氶€氳繃銆?
- `pytest tests/convert/test_qwen4_moe.py`锛? passed銆?
- `build-dev` 鐨?`ninfer_qwen4_config_test`锛氭墦鍗?`ok`銆侀€€鍑虹爜 0锛堟矙绠卞唴杩愯闇€鎶?`TEMP`/`TMP` 鎸囧埌宸ヤ綔鍖猴級銆?
- 鐪熷疄浜х墿鍔犺浇鍐掔儫锛歚ninfer.exe out/qwen4_35b_a3b_q4e_q8.ninfer --prompt hello --max-context 256 --max-new 1 --greedy` 搴旇秺杩囨潈閲嶅姞杞戒笌鍓嶇鍒濆鍖栵紝杩涘叆灏氭湭瀹炵幇鐨勬暟鍊艰矾寰勬椂缁欏嚭鏄庣‘閿欒锛岃€屼笉鏄舰鐘?缁戝畾閿欒銆?
- 浣嶇疆瀹归噺娴嬭瘯锛歚max_context=262144` 涓?artifact 鐨?1048576 骞跺瓨銆?

## 10. 鍙傝€?llama.cpp锛氬彧鎶婃敞鎰忓姏鏀炬樉瀛樼殑鍋氭硶

### 10.1 瀹冨疄闄呮€庝箞鍋?

llama.cpp 娌℃湁鍚嶄负"鍙斁娉ㄦ剰鍔?鐨勫紑鍏筹紱瀹冪敱 `common/fit.cpp` 鐨勮嚜鍔ㄦ斁缃樁姊疄鐜帮紙`--fit` 榛樿寮€锛宍common/arg.cpp:2876`锛夛細

- `LAYER_FRACTION_ATTN`锛氬彧鍓╂敞鎰忓姏锛坄ffn_*` 鍏ㄩ儴涓嬫矇锛夛紝鏄渶鍚庢墜娈碉紱
- `LAYER_FRACTION_UP`锛氭敞鎰忓姏 + up锛?
- `LAYER_FRACTION_GATE`锛氭敞鎰忓姏 + up + gate锛?
- `LAYER_FRACTION_MOE`锛氶櫎绋€鐤忎笓瀹跺鍏ㄦ斁 GPU锛坄blk\.\d+\.ffn_(up|down|gate_up|gate)_(ch|)exps`锛夈€?

鑷姩鏀剧疆鍏堢缉 `n_ctx`锛屽啀浠庡悗寰€鍓嶉€愬眰鏀剧瀵嗛儴鍒嗭紱绗竴涓斁涓嶄笅鐨勫眰鐢ㄥ畠鑷繁鐨?fraction 婧㈠嚭锛屼箣鍚庣粺涓€鎸?MOE 婧㈠嚭锛坄fit.cpp:615-682`锛夛紝鏈€鍚庨樁娈电敤 UP鈫扜ATE鈫扐TTN 灏濊瘯鎶婃洿澶氬眰鎷夊洖 GPU锛坄fit.cpp:922-949`锛夈€傛樉寮忓紑鍏虫槸鍙︿竴鏉¤矾锛歚-ot/--override-tensor`銆乣-cmoe/--cpu-moe`锛堟墍鏈変笓瀹跺湪 CPU锛夈€乣-ncmoe/--n-cpu-moe N`锛堝墠 N 灞備笓瀹跺湪 CPU锛夈€乣-ncffn`锛屼互鍙?`--moe-cache-mib` 鐨勪笓瀹剁儹缂撳瓨銆俀wen4 鐨勫紶閲忓悕涓庤繖浜涙鍒欏尮閰嶏紙涓撳 `ffn_*_exps`锛屽叡浜笓瀹?`ffn_*_shexp`锛夛紝鎵€浠?`-cmoe` 浼氭伆濂藉彧涓嬫矇 256 涓撳銆?

### 10.2 涓轰粈涔?鍙斁娉ㄦ剰鍔?鑳藉伐浣?

鍏抽敭涓嶆槸"娉ㄦ剰鍔涘眰灏?锛岃€屾槸**涓绘満涓婄殑鏉冮噸鐢?CPU 鐩存帴璁＄畻**锛歭lama.cpp 鐨?CPU backend 灏卞湴璇荤郴缁熷唴瀛樺仛 `mul_mat`锛屾瘡 token 鍙寜璺敱璇?1.0B 鍙傛暟锛坬4 鈮?534MB锛夛紝DDR5-6000 鍙岄€氶亾绾?10ms/token銆侴PU 渚у彧淇濈暀娉ㄦ剰鍔涖€並V銆佸叡浜笓瀹跺拰璺敱锛屾墍浠?262k 涓婁笅鏂囦篃鏀惧緱涓嬨€?

NInfer 鏄崟 GPU 寮曟搸锛屾病鏈?CPU 璁＄畻鍚庣銆傜瓑浠风殑鐪佹樉瀛樻墜娈靛彧鑳芥槸**涓绘満椹荤暀 + 姣?token 涓婁紶闇€瑕佺殑鍒囩墖**锛氬悓鏍?534MB/token锛孭CIe 4.0 x16 鈮?21ms/token锛岀害 45 tok/s 涓婇檺锛屾瘮 llama.cpp 鎱竴鍊嶏紝浣嗕粛鍙敤銆?

娉ㄦ剰 llama.cpp 鐨勫彟涓€涓簨瀹烇細KV 鍙互鐣欏湪 GPU 鑰屾潈閲嶅湪 CPU锛屽洜涓烘敞鎰忓姏鍦?GPU 涓婃墽琛岋紱杩欐鏄?NInfer 鍙互鐓ф惉鐨勮竟鐣屸€斺€?*KV 涓庢敞鎰忓姏甯搁┗锛屼笓瀹舵寜闇€**銆?

### 10.3 鐑笓瀹剁紦瀛橈紙PR #27861 鐨勫疄娴嬶級

`--moe-cache-mib` 涓?CPU 椹荤暀鐨勪笓瀹朵繚鐣欎竴鍧?GPU 缂撳瓨锛堟寜灞傚垎缁勩€佹瘡 GPU 涓€浠斤級锛岀敤 CRF/ClassLRU 绛栫暐绠＄悊锛坄src/llama-moe-cache.cpp`锛夈€傚懡涓洿鎺ヨ蛋缂撳瓨寮犻噺锛涙湭鍛戒腑鐢?CPU 绠椼€丟PU 渚х敤闆舵潈閲嶅搼妲藉弬涓?`mul_mat_id`锛寃orker 绾跨▼寮傛涓婁紶銆?

Qwen3.8-Flash-Next锛?12 涓撳銆?0 璺敱/灞傘€?8 灞備笓瀹跺湪涓绘満銆?脳3090 + 鍙?Xeon锛夊疄娴嬶細

- 闈欐€佸€炬枩寰堝皬锛歵op-32 鐑〃鍙鐩栫暀鍑洪泦 10%锛堝潎鍖€鏄?6.2%锛夛紱
- 鏃堕棿灞€閮ㄦ€у緢寮猴細姣忓眰 LRU-64 鍛戒腑 67%銆丩RU-128 鍛戒腑 81%锛?
- 48 妲?灞傦紙鈮?.1GiB锛夋椂 decode 浠?18.4 鎻愬埌 24.2 tok/s锛?31%锛夛紝姣忔绾?2 娆′笂浼?灞傦紱寮傛涓婁紶鏄敹鐩婃垚绔嬬殑鍓嶆彁銆?

瀵?NInfer 鐨勬崲绠楋細534MB/token 鐨勬壂鎻忛檷鍒?~160MB/token锛?0% 鍛戒腑锛夋椂绾?7ms锛屾帴杩?llama.cpp 鐨?CPU 璁＄畻姘村钩锛?28 妲芥椂 <5ms銆?

### 10.4 鍙€熼壌涓庝笉鍙収鎼?

鍙€熼壌锛?

- 棰勭畻浼樺厛绾э細KV/鐘舵€?> 娉ㄦ剰鍔?鍏变韩 > 涓撳銆?
- 涓绘満椹荤暀鐨勯€氱敤璁炬柦锛歚Residency::Host`锛坄src/artifact/binder.h:13`銆乣binder.cpp:35-63`锛? `src/core/host_kv_arena.h` 鐨勯〉寮忎富鏈哄唴瀛橈紝PLE 鐨?128 鍒嗙墖锛埪? G3锛変笌涓撳鍙互鍏辩敤銆?
- 姣忓眰鍥哄畾妲戒綅 + 姣?token 鍒囩墖鐨?H2D + 寮傛鍙岀紦鍐?+ 妲借〃锛岄獙鏀舵寚鏍囨槸鍛戒腑鐜囥€佷笂浼犲瓧鑺傘€乨ecode tok/s銆?

涓嶅彲鐓ф惉锛?

- CPU 璁＄畻銆乵map銆佺鐩樻祦寮忥紙閭ｆ槸鍙︿竴涓骇鍝佺殑鍙栬垗锛夈€?
- 灏卞湴璁＄畻锛歂Infer 鍙兘涓婁紶锛?5 tok/s 鐨?PCIe 涓婇檺瑕佸啓杩涢鏈熴€?
- 鎶?娉ㄦ剰鍔涘眰"褰撶嫭绔嬪彲鎼崟鍏冿細娉ㄦ剰鍔涗笌 KV 蹇呴』鍚岃澶囷紙llama.cpp 鑷繁涔熷姝わ紝`llama-model.cpp:550`锛夈€?

### 10.5 鏈€灏忚璁?

1. host 鏉冮噸 arena锛堝ぇ鍧楀垎閰嶃€侀〉瀵归綈銆佹寜闇€ `Upload` 鍒囩墖锛夛紝涓撳涓?PLE 鍏辩敤銆?
2. 姣忓眰 `K_slots` 涓笓瀹舵Ы鐨勮澶?slab锛涙瘡 token 鐢辫矾鐢卞櫒 top-8 鐢熸垚 (expert, slot) 琛紝鏈懡涓妸 1.67MB 鐨?q4 涓夌煩闃靛垏鐗囧紓姝ユ嫹鍏ワ紱`mul_mat_id` 璇绘Ы琛ㄣ€?
3. 妲借〃鐢?int32锛坅rtifact 鏀寔 int32 鐩存帴鍙傛暟锛夈€?
4. 楠屾敹锛氬懡涓巼銆佷笂浼犲瓧鑺傘€乨ecode tok/s锛涘彧鍦?16GB 鐩爣鍚敤銆?

### 10.6 瀵规湰椤圭洰 32GB / 16GB 鐨勬剰涔?

| 鏀剧疆 | 鏉冮噸 | KV锛?M / 262k / 128k锛?| 宸ヤ綔鍖?| 鍚堣 | 閫傜敤 |
|---|---|---|---|---|---|
| 鍏?q4 涓诲共 + PLE 涓绘満 | 18.6GB | 10.3 / 2.7 / 1.3GB | ~3GB | 31.9 / 24.3 / 22.9GB | 32GB 1M 寰堢揣锛?62k 鑸掗€?|
| q4 涓撳涓绘満 + q8 绋犲瘑 + 48 妲?| 3.5GB | 10.3 / 2.7 / 1.3GB | ~3GB + 3.2GB | 20.0 / 12.4 / 11.0GB | 24GB 鍙?1M锛?6GB 鍙?262k |

涓绘満鍐呭瓨锛氫笓瀹?q4 闇€ ~28.4GB锛孭LE q4 鍐?~10.9GB锛屾湰鏈?63.8GB 澶熺敤銆傜粨璁轰笉鍙橈細P7 鏄?16GB 浜у搧绾跨殑鑳藉姏锛屼笉鏄?32GB 涓婅窇 Qwen4 鐨勫墠鎻愶紱32GB 榛樿涓嶅惎鐢ㄣ€?

### 10.7 寤鸿

- 涓嶅湪寮曟搸閲屽紩鍏?CPU 璁＄畻銆乵map 鎴栫鐩樻祦寮忋€?
- P0 鍏堝缓 host arena + gather 璁炬柦锛圥LE 鍏堣惤鍦帮級锛屾帴鍙ｆ寜"涓撳鐑紦瀛樺彲澶嶇敤"璁捐銆?
- 椤哄簭鐓?llama.cpp锛氬厛瀹氫笂涓嬫枃涓?KV锛埪?.1锛夛紝鍐嶅畾涓撳鏀剧疆銆?
- 鏄惁鎶?涓撳 host 椹荤暀 + 鐑紦瀛?鍋氭垚 P7 浜у搧鑳藉姏锛氬凡纭鍒楀叆璺嚎鍥撅紝闈㈠悜 16GB 浜у搧绾匡紱褰撳墠**鏆傚仠**锛屽疄鏂借鍒掍笌鎺㈢储璁板綍瑙?搂10.8銆?

### 10.8 P7 瀹炴柦璁″垝涓庢帰绱㈣褰曪紙2026-12-06锛屾殏鍋滃緟鍋氾級

鎸夌敤鎴疯姹傛殏鍋滐紝浣嗘妸鍙鎬ц瘎浼般€佸凡纭鐨勪簨瀹炪€佸垎闃舵璁″垝鍜岄獙璇佸彛寰勫叏閮ㄨ褰曞湪姝わ紝鍚庣画鍙洿鎺ユ帴缁紙搂10.5 鐨勬渶灏忚璁′粛鐒舵湁鏁堬級銆?

**缁撹**锛氭満鍒跺彲琛屸€斺€?涓撳甯搁┗涓绘満 + 璁惧妲?+ 鎸夐渶涓婁紶"鍦ㄧ幇鏈?`Residency::Host` 閫氳矾涓婂氨鑳芥惌璧锋潵锛涚湡姝ｉ毦鐨勬槸 MoE 鍐呮牳鎸夊父椹绘潈閲嶇壒鍖栵紝浠ュ強 PCIe 浼犺緭棰勭畻銆傜矖浼?MVP锛?6GB 鍗°€佸崟璇锋眰瑙ｇ爜锛?鈥? 澶╋紝鍙敤鐗堬紙棰勫彇 + 鐑紦瀛?+ 棰勫～鍏呮祦寮忥級鍐?2鈥? 澶╋紝鏀跺熬 2鈥? 澶┿€?

**宸茬‘璁ょ殑浜嬪疄锛堟湰娆￠€傞厤杩囩▼涓獙璇佽繃锛?*

- 涓绘満椹荤暀閫氳矾宸茶窇閫氾紝涓嶆槸绾搁潰璁捐锛歚artifact::Residency::Host`锛坄src/artifact/binder.h:13`銆乣binder.cpp:35-63`锛夆啋 `MaterializedArtifact::host_parent` 鈫?`native_weight`锛坄src/core/weight_view.cpp:271`锛夛紱PLE 鐨?21.76 GB 琛ㄥ氨鏄繖鏍峰父椹讳富鏈虹殑锛屾瘡涓?token 鍦ㄤ富鏈轰笂瑙ｇ爜 q8 琛屽啀 H2D锛坄src/models/qwen4_moe/execution/ple_gather.cpp`锛夛紝璁惧绔彧鏀?`[2048, T]` 鐨?embedding銆?
- 涓撳鍦ㄥ埗鍝侀噷鐨勫瓨鍌ㄥ舰鎬侊細杞崲鍣ㄦ寜灞傛妸 256 涓笓瀹舵墦鍖呮垚**姣忓眰涓や釜瀵硅薄**鈥斺€擿gate_up` 涓?`[262144, 2048]`锛?56 脳 2脳512 琛岋級q4_g64锛宍down` 涓?`[131072, 2048]` q5_g64锛坙ayer 34/38/39 鐨?down 鏄?q6锛夛紱姣忓眰绾?461 MB锛?0 灞傚悎璁＄害 **18.4 GB**锛涘崟涓笓瀹剁害 **1.8 MB**锛坓ate_up 1.12 MB + down 0.69 MB锛夈€?
- 铻嶅悎 bank 鐨勭壒鍖栫偣鍐冲畾浜嗕笉鑳界洿鎺ュ鐢細`src/ops/weight_input.cpp:269-285` 瀵逛笓瀹?q8/q4 鍙帴鍙楀浐瀹?geometry锛坣=1024/2048/4096鈥︺€佷笓瀹?`<256, 2脳512, 2048>` 绛夛級锛宍:296-301` 鍥哄畾 `router bf16 + shared q8 + down q8 + (gate q4 & down q5/q6)` 缁勫悎锛沗src/ops/linear/q8/q8_dispatch.cpp` 涓?`bf16_dispatch.cpp` 鐨?schedule 琛ㄦ寜 `(n, k)` 闈欐€侀€夋嫨銆傛Ы浣嶆潈閲嶆瘡灞?姣?token 鍙樺寲锛岃繖浜?bank 鐢ㄤ笉涓娿€?
- 鐢ㄦ埛鍐崇瓥锛氫笉鍋?2-bit 浣庢瘮鐗规浛浠ｆ柟妗堬紝鍧氭寔"涓撳 host 椹荤暀 + 璁惧鐑紦瀛?锛堝師鏂规锛夈€?

**闅剧偣鍒嗚В**

1. **鍔ㄦ€佹潈閲?*锛氫笓瀹舵寚閽堥殢鏃跺彉鍖栵紱鍗曚笓瀹剁煩闃靛緢鐦︼紙`1脳2048脳512`锛夛紝閫氱敤 `ops::linear` 鐨勬晥鐜囦細鏄庢樉浣庝簬铻嶅悎 bank銆侻VP 鍏堣蛋 general 璺緞锛屽悗缁啀鑰冭檻"姣忔Ы鍥哄畾褰㈢姸鐨勫皬 bank"銆?
2. **浼犺緭棰勭畻**锛堟湰鏈?PCIe 4.0 x16锛屼繚瀹堟寜 12 GB/s 浼帮級锛?
   - 瑙ｇ爜 batch=1锛氭瘡灞傛渶澶?8 涓笉鍚屼笓瀹?鈮?14.5 MB 鈫?40 灞?鈮?**580 MB/token** 鈫?鈮?8 ms/token锛堢害 20 tok/s锛夛紝姝ゆ椂鍑犱箮鍏ㄨ鎷疯礉鏃堕棿鍗犳嵁锛涜嫢鏈?8鈥?0 GB 鐑紦瀛樸€佸懡涓巼 70 %锛屽垯 鈮?74 MB/token 鈮?14.5 ms锛?0+ tok/s锛夈€?
   - 棰勫～鍏咃細1k-token chunk 鍩烘湰鍛戒腑鍏ㄩ儴 256 涓撳锛屾瘡灞?461 MB銆佹暣鍧?鈮?**18.4 GB** 鈫?鈮?.5 s/chunk锛宲refill 浼氫粠 2.8k 闄嶅埌 **绾?650鈥?00 tok/s**銆?
3. **璋冨害涓庡叡瀛?*锛氳矾鐢?鈫?閫夋Ы 鈫?寮傛 H2D锛堝弻缂撳啿锛夆啋 璁＄畻锛涢濉厖涓?8 璺苟鍙戣В鐮佺殑涓撳闆嗗悎涓嶅悓锛堟渶鍧?64 涓撳/灞傦級锛涜繕瑕佷笌 PLE staging銆丵SA 绋€鐤忔敞鎰忓姏銆佹姇鏈鸿В鐮佸叡瀛橈紙PLE 宸插洜姝ょ鐢?CUDA Graph锛夈€?
4. **鏄惧瓨棰勭畻**锛?6 GB 鍗′笂 KV 262k锛坆f16锛変篃瑕佺害 2.7 GB锛埪?0.6 琛級锛岃鍜屼笓瀹舵Ы鍏变韩锛涙Ы 48 涓?灞?鈮?7 MB銆?

**鍒嗛樁娈佃鍒?*

| 闃舵 | 鍐呭 | 浼拌 | 楠屾敹 |
|---|---|---|---|
| P7.0 鎺㈤拡 | 鐙珛灏忕▼搴忥細pinned host鈫抎evice 瀹炴祴甯﹀锛涘崟灞?top-8 涓撳 鈫?涓婁紶 14.5 MB 鈫?generic GEMM"鑰楁椂鎷嗚В | 0.5 澶?| 鏁板瓧鍙鐜帮紙卤10 %锛夛紝浜у嚭琛ㄦ牸 |
| P7.1 MVP | decode batch=1 閫愬眰娴佸紡锛沗--expert-host`锛堢瓑浠?llama.cpp 鐨?`-cmoe`锛夛紱dense/鍏变韩涓撳甯搁┗锛屽彧娴佸紡 routed experts锛?8 妲?灞?slab | 1鈥? 澶?| 16 GB 鍗¤兘璺?35B锛涜椽蹇冭緭鍑轰笌甯搁┗璺緞閫?token 涓€鑷达紱tok/s 鍏ユ枃妗?|
| P7.2 鍙敤 | 鍙岀紦鍐查鍙栵紙灞傞棿閲嶅彔锛夈€佷笓瀹剁儹缂撳瓨锛圠RU/LFU锛宍--expert-cache-mb`锛夈€侀濉厖鏁村眰娴佸紡 + chunk 鍒嗗潡銆乴auncher 16 GB 棰勮 | 2鈥? 澶?| 鍛戒腑鐜?涓婁紶瀛楄妭/鍚炲悙涓夊紶琛紱1k prompt 绔埌绔彲鐢?|
| P7.3 鏀跺熬 | QSA/PLE/鎶曟満瑙ｇ爜浜や簰銆? 璺苟鍙戯紙涓撳骞堕泦锛夈€?7B 鍥涗骇鐗?+ Qwen4 甯搁┗鍥炲綊銆佹枃妗ｄ笌鎬ц兘椤?| 2鈥? 澶?| 鍥炲綊鍏ㄧ豢锛浡?0.6 棰勭畻琛ㄦ崲鎴愬疄娴?|

**璁捐鑽夋锛圡VP锛?*

- 涓绘満 arena锛氬鐢?PLE 鐨?host 缁戝畾鏈哄埗锛屼絾涓撳闇€瑕?鍙笂浼犲垏鐗?鑰岄潪鍙鏁磋〃鈥斺€斿湪 `WeightView` 鐨?host 鎸囬拡涓婄洿鎺?`cudaMemcpyAsync` 鍒拌澶囨Ы锛堥〉瀵归綈锛夈€?
- 璁惧妲斤細姣忓眰 `K_slots` 涓?q4/q5 slab锛堟寜鏍煎紡鍒嗘睜锛夛紝妲借〃 int32锛坋xpert 鈫?slot锛夛紝鏈懡涓厛涓婁紶锛涙窐姹扮敤 clock/LRU銆傛Ы鎻忚堪绗︽寜妲藉浐瀹?`(n, k)`锛岄伩鍏嶆瘡娆￠噸寤?kernel 鍙傛暟銆?
- MoE 璁＄畻锛歚moe_ffn_dynamic(hidden, slot_table, 鈥?`锛歡ate_up 鐢?generic q4 GEMM锛堟寜妲芥寚閽?+ int32 妲借〃锛夛紝SiLU脳gate锛宒own 鐢?generic q5锛況outer 涓?shared expert 甯搁┗涓嶅彉銆?
- 棰勫彇锛氬湪璁＄畻绗?L 灞?FFN 涔嬪墠瀵?L+1 灞傚彂 `cudaMemcpyAsync` 鍒扮浜岀粍妲斤紱浜嬩欢/娴佸悓姝ワ紱瑙ｇ爜姣忚疆涓€娆°€?
- 棰勫～鍏呰蛋"鏁村眰涓婁紶 + 鐜版湁 bank"鏇村垝绠楋紙姣忓眰 461 MB锛夛紝decode 璧版Ы琛紱涓よ€呭叡鐢?slab銆?
- 寮€鍏筹細`--expert-host` / `--expert-cache-mb`锛涢粯璁ゅ叧闂紝鍙湪 16 GB 妗?launcher 棰勮寮€鍚€?

**楠岃瘉鍙ｅ緞**

- 姝ｇ‘鎬э細鍚屼竴璐績 prompt锛孭7 涓庡父椹昏矾寰?token 搴忓垪涓€鑷达紙鈮?048 绋犲瘑涓?>2048 绋€鐤忓悇鎶芥牱 32/128 token锛夈€?
- 鎬ц兘锛歨ost鈫抎evice 瀹炴祴甯﹀銆佹瘡灞備笂浼犲瓧鑺傘€佺儹缂撳瓨鍛戒腑鐜囥€乨ecode/prefill tok/s锛涗笌 搂10.6 棰勭畻琛ㄥ鐓с€?
- 鍥炲綊锛?7B 鍥涗釜浜х墿锛坄qwen3_8_27b_a8`銆乣dflash2`銆乣dspine`銆乣GSQ-RCO`锛? Qwen4 甯搁┗璺緞锛汸7 鍏抽棴鏃朵笉寰楁敼鍙樼幇鏈夎涓猴紱`ninfer_*_test` 鍏ㄧ豢銆?
- 杈圭晫锛歨ost 鍐呭瓨涓嶈冻銆佹Ы涓嶈冻锛堝己鍒舵窐姹帮級銆乥atch>1銆佹姇鏈鸿В鐮佸悓鏃跺紑鍚€?

**椋庨櫓涓庡紑鏀鹃棶棰?*

- 鏈満 PCIe 瀹炴祴甯﹀鑻ヤ綆浜?8 GB/s锛岃В鐮佷細鎺夊埌 10 tok/s 閲忕骇锛岄渶瑕侀噸鏂拌瘎浼颁骇鍝佷环鍊笺€?
- Windows pinned memory / WDDM 鐨勬嫹璐濆紑閿€锛涘ぇ鍧?`cudaHostRegister` 杩樻槸閫愬眰 pinned銆?
- 閫氱敤 q4/q5 鍗曚笓瀹?GEMM 鍙兘鍙湁 bank 鐨?1/3鈥?/2锛?姣忔Ы鍥哄畾褰㈢姸 bank"鏄悗缁紭鍖栫偣銆?
- 8 璺苟鍙戞椂涓撳骞堕泦鑶ㄨ儉锛堟渶澶?64 涓撳/灞傦級锛岄绠楄鎸夋渶鍧忔儏鍐电畻銆?
- 16 GB 涓?KV 262k 闇€ 2.7 GB锛涙槸鍚﹁ KV 閲忓寲鑵惧嚭妲界┖闂达紝灞炵嫭绔嬭棰樸€?
- 涓?PLE锛堝凡 eager锛夈€丵SA 绋€鐤忥紙>2048锛夊悓鏃跺惎鐢ㄦ椂鐨勬樉瀛?鏃跺簭闇€瑕佷竴璧锋祴銆?

## 11. 瀹炴柦杩涘睍锛圥0 / P2 / P2b / P3锛?

鏈妭璁板綍褰撳墠鍒嗘敮宸茶惤鍦扮殑浜嬪疄锛屼綔涓?搂9 娓呭崟鐨勫疄闄呯姸鎬佽ˉ鍏呫€?

### 11.1 P0锛氬姞杞戒笌瀹归噺璇箟锛堝凡瀹屾垚锛?

- `out/qwen4_35b_a3b_q4e_q8.ninfer`锛堝崟鏂囦欢 44.58 GB锛?318 涓璞★級鍙姞杞斤細20.0 GiB 鏉冮噸 4.5s锛垀4.5 GiB/s锛夛紝鍓?27 token 鍦?~100ms 鍐呭畬鎴愩€?
- `tests/models/qwen4_moe/test_config.cpp`锛坄ninfer_qwen4_config_test`锛夎鐩?`max_position_embeddings=1048576` 涓嶈杩愯瀹归噺瑁佸壀銆丠C/QSA/PLE 鎷撴墤銆乻igmoid gate銆丳LE 鍝堝笇琛ㄤ笌璐熶緥銆?
- 淇鐨?P0 缂洪櫡锛歯ull normalizer锛沗text_config.mtp` 瀹芥澗鎴愬憳锛沗Use` 缂哄け锛坄text/hyper/mixer/in_down` 绛夛級锛決wen4 鏃?`text/final_norm` 鏃?collapse 璧版嫹璐濓紱Qwen4 鐗规畩 token `` 瀵艰嚧 thinking control 鑷澶辫触锛堟敼涓哄彧瑕佹眰寮€澶存爣璁扮簿纭級锛泀8/bf16 dispatch 鏃犲尮閰嶅舰鐘舵椂鐨勯€氱敤鍥為€€锛汫DN sigmoid 杈撳嚭 gate锛坄gated_rmsnorm` + `GatedSigmoid` 灏惧鐞嗭級銆?
- P0 鍔犺浇澶辫触淇℃伅鐨勫畾浣嶆柟娉曪細缁?`src/models/qwen4_moe/model.cpp` 鐨?Use 鎶ラ敊鍔犱笂鍙傛暟鍚嶄笌 uses 璁℃暟銆?

### 11.2 P2/P2b锛欻yperConnection 涓?PLE锛堝凡瀹屾垚锛?

- 鏂扮畻瀛愶細`mul_scalar`銆乣scaled_sigmoid`銆乣hyper_mix`銆乣hyper_inject`銆乣repeat_streams`銆乣ple_gate`銆乣ple_scale`銆乣ple_conv`銆乣ple_conv_state_update`锛涘叏閮ㄦ湁 FP64/FP32 oracle 娴嬭瘯锛坄ninfer_hyper_test` 杈撳嚭 `OK hyper`锛宍ninfer_ple_math_test` 杈撳嚭 `OK ple`锛夈€?
- PLE 璇箟锛堝榻?HF锛夛細`gate = (危 key路query)/sqrt(hidden)`锛宍|gate|.clamp_min(1e-6).sqrt() * sign(gate)`锛沗gated = sigmoid(gate)*value`锛沗out = gated + silu(conv(norm_conv(gated), dilation=3, kernel=4))`锛沜onv state 闀垮害 9銆?
- PLE 琛ㄥ父椹讳富鏈猴細`plex` 鐨?128 涓?q8 鍒嗙墖锛坄[1250028,128]`锛宷8_g32_fp16/row_split_k128_v1锛夐€氳繃 `Residency::Host` 缁戝畾锛宍row = head_offsets[band] + hash`銆乣shard = row / shard_rows`銆乣row_in_shard = row % shard_rows`锛屼富鏈鸿В鐮?q8 缁勫悗 H2D 鍒?`[2048,T]`銆?
- 鎺ョ嚎锛歚run_layers` 鐨?hyper 鍒嗘敮鍦ㄥ眰棣栬皟鐢?`ple_inject`锛圥LE 浣滅敤鍦?8192 瀹?residual 涓婏級锛沗norm_key/norm_query/norm_conv` 鎸?2048 涓€缁勫仛鍒嗙粍 RMSNorm銆?
- PLE 闇€瑕侀€愯疆 host 璁＄畻锛屾棤娉曟斁杩?CUDA Graph锛歚planning/startup.cpp` 瀵?PLE 妯″瀷绂佺敤鍥撅紙`allowance 0 B`锛夛紝decode 璧?eager锛沗batch > 1` 鐨?decode 鏄惧紡鎶ラ敊锛堝緟鎵归噺 staging锛夈€?
- 宸茬煡寰呭姙锛歞ecode 鐨?round-input staging 浠嶇敱 Program 鍦ㄦ瘡杞墠瀹屾垚锛堝綋鍓嶅崟璇锋眰鍙敤锛夛紝鎵归噺璺緞鏈疄鐜帮紱PLE 鐨?conv state 鐢辨墽琛屽眰绉佹湁 `PleRuntime` 鎸佹湁銆?

### 11.3 P3锛氭暟鍊肩瓑浠锋€э紙tiny 澶瑰叿宸查棴鐜級

- 寤虹珛 tiny2 宸垎澶瑰叿锛歚out/qwen4-35b-a3b/tiny2` 鐢ㄧ湡瀹?config 浣嗛殢鏈烘潈閲嶃€乭idden 2048銆? 灞傦紙GDN + full锛夈€?56 涓撳 top-8銆丳LE 钀?layer 0锛屽瓧鍏镐繚鎸?248320 浠ュ鐢ㄧ湡瀹?tokenizer锛涘弬鑰冨疄鐜颁负 transformers 5.26 鐨?`Qwen4MoeForConditionalGeneration`锛坒p32 CPU锛宍use_kernels=False`锛夈€?
- 瀵规瘮鍙ｅ緞锛氬悓涓€ prompt锛坮aw 妯℃澘锛? 涓?token锛夋渶鍚庝竴涓綅缃殑 logits锛屽幓鍧囧€间綑寮︼紱閫愬眰娈嬪樊瀵规瘮鐢?`model.language_model.layers[i]` 杈撳嚭銆?
- 瀹氫綅骞朵慨澶嶇殑涓夊鎺ョ嚎閿欒锛堝潎灞?PLE/甯冨眬灞傦級锛?
  1. `ple_gather_host` 鎶?staged 缂撳啿鍖哄啓鎴?band 涓诲簭锛岃€?`PlePlan::embedding` 鏄?token 涓诲簭锛坄t*width + d`锛夛紱
  2. `ple_scale` 鐨?`value` 涓嬫爣浠嶆寜 channel 涓诲簭锛坄d*tokens + t`锛夛紝鏀逛负 token 涓诲簭锛?
  3. `ple_conv` 鐨勬娊澶存柟鍚戯細鍙傝€?`causal_conv1d_fn(padding=(K-1)*dilation)` 鍦ㄥ洜鏋滆鍓悗绛変环浜?`x[t-(K-1-k)*dilation]`锛屼笖 conv 鏉冮噸鎸?`[kernel, channels]` 瀛樺偍锛坅rtifact `[4,8192]`锛夈€?
- 褰撳墠涓€鑷存€э紙q8 浜х墿 vs fp32 鍙傝€冿級锛歚ple/key|keyn|queryn|value|gated|normed|out` 浣欏鸡 1.0000锛宭ayer0/layer1 娈嬪樊浣欏鸡 0.9999鈥?.0000锛屾渶缁?logits 浣欏鸡 **0.9998**銆佹爣鍑嗗樊 0.4469 vs 0.4449锛沢reedy 棣?token 涓庡弬鑰冧竴鑷达紙190906锛夈€?
- 绗簩涓?token 璧峰嚭鐜板垎姝х殑鍘熷洜宸茬‘璁ゆ槸 bf16 logits 閲忓寲骞跺垪锛氬弬鑰?fp32 鐨?top1/top2 闂磋窛浠?0.0083锛屽皬浜?bf16 鍦?1.9 澶勭殑 ulp锛?.0078锛夛紝寮曟搸 logits 涓よ€呭悓鍊硷紝argmax 鍙栬緝灏?id鈥斺€斿睘鏁板€肩簿搴﹁€岄潪鎺ョ嚎閿欒銆?
- 闀夸笂涓嬫枃锛堣法 prefill chunk銆佲墹2048 浠嶈蛋 dense 鍥犳灉娉ㄦ剰鍔涳級锛?110 token 鐨?prompt锛?024 + 86 涓や釜 chunk锛夊鍙傝€?fp32 鐨勬渶缁?logits 浣欏鸡 **0.99982**銆佹爣鍑嗗樊 0.44641 vs 0.44645銆乼op-5 瀹屽叏鐩稿悓銆乤rgmax 涓€鑷达紙198202锛夈€傝法 chunk 鐨?rope 浣嶇疆銆並V 杩藉姞銆丳LE conv 鐘舵€佷笌鍘嗗彶鍝堝笇鍧囨纭€?
- 璇ラ暱 prompt 棣栨杩愯鏆撮湶鐪熷疄缂洪櫡锛歚qwen4_moe` 鐨?workspace 瑙勫垝浠庢湭涓?HyperConnection/PLE 棰勭暀 scratch锛坄execution/text.cpp` 鐨?`hyper_scratch`銆乣wide_a/wide_b/sublayer`銆乣ple_inject` 鐨?8 鍧椾腑闂撮噺锛夛紝杩愯鏃朵粠 arena 鐜板垎閰嶏紝T鈮?40 鍗?`bad allocation`銆傚凡鍦?`program/planning/startup.cpp` 鐨?`target_body` 涓寜杩愯鏃堕『搴忚鍒掞紙`workspace::hyper_roots` 甯搁┗銆乣workspace::ple_scratch` 閫愬眰 scope锛夈€?
- 浠嶅緟鍋氾細>2048 瑙﹀彂 QSA/indexer 鐨勭█鐤忕瓑浠锋€с€佺湡瀹?35B 浜х墿涓庡弬鑰冭緭鍑虹殑瀵硅瘽鎶芥牱瀵规瘮銆?

### 11.4 褰撳墠楠岃瘉鐘舵€?

- `build-4080s`銆乣build-dev` 鍏ㄧ豢锛沗ninfer_ple_math_test`锛坄OK ple`锛夈€乣ninfer_hyper_test`锛坄OK hyper`锛夈€乣ninfer_qwen4_config_test`锛坄ok`锛夈€乣ninfer_indexer_ops_test`锛坄OK indexer`锛夈€乣ninfer_qwen3_5_frontend_test`銆乣ninfer_decode_graph_test` 鍏ㄩ儴 exit 0銆?
- 宸垎鐢ㄧ殑涓存椂 dump/寮€鍏筹紙`NINFER_DUMP_LAYERS`/`NINFER_DUMP_LOGITS`/`NINFER_DUMP_DECODE`/`NINFER_TRACE_*`/`NINFER_SKIP_PLE`/`NINFER_PLE_DEBUG`锛夊凡浠庢簮鐮佺Щ闄わ紱P4 璋冭瘯鏈熼棿鍙堥噸鏂板姞鍥炰簡 `NINFER_DUMP_LOGITS`锛孭4 鏀跺熬鏃跺繀椤诲啀娆″垹闄ゃ€?

### 11.5 P4锛歈SA/indexer锛堝凡瀹屾垚锛?

鍙傝€?`D:\TMP\qwen4_modeling.py` 涓?`transformers.masking_utils`锛?

- indexer 杈撳叆鏄?*褰掍竴鍖栧墠**鐨?hidden锛沗index_qk_proj`锛坄[640,2048]`锛夋媶鎴?q锛坄indexer_n_heads=4` 脳 128锛変笌 k锛坄indexer_kv_heads=1` 脳 128锛夈€?
- q锛歚q_layernorm`锛坲nit-offset RMSNorm锛宧ead_dim锛夊悗鍋?rope锛沜os/sin 鍙?group 璧峰浣嶇疆鐨勶紙`apply_rotary_pos_emb(..., unsqueeze_dim=2)`锛夈€?
- k 鍘嬬缉锛歱ool 涓?`indexer_compress_ratio=4` 涓?token锛涙瘡 pool 鍙?`k`銆乣cos`銆乣sin` 鐨?*鍧囧€?* 鈫?`k_layernorm` 鈫?鐢?pool 璧峰 token 鐨?cos/sin 鍋?rope銆備笉瓒?4 鐨勫熬閮ㄧ敱 cache 鐨?tail 璺ㄦ淇濈暀锛堢紪鐮佸閲忎笌 decode 涓€鑷达級銆?
- 鎵撳垎锛歚scores = relu(q路k岬€).sum(heads) / sqrt(128)`锛屽嵆姣?pool 涓€涓垎鏁般€?
- 閫夋嫨锛歚group_budget = budget/group_size = 2048/4 = 512`锛屽彧浠?*瀹屾暣** pool 閲屽彇 top-512锛屽睍骞虫垚 2048 涓€昏緫 token index锛屽啀琛ヤ笂鏈畬鎴愮殑 tail锛坄group_size-1` 涓紝瓒呭嚭棰勭畻锛夛紝鍏朵綑鐢?`-1` 濉厖锛沵ask 鍙繚鐣欒繖浜涚墿鐞?KV 浣嶇疆锛坈asuality 宸茬敱绱㈠紩淇濊瘉锛屼笉鍐嶅彔鍔?dense causal mask锛夈€?
- 鈮?048 鏃?`complete_groups 鈮?512 == group_budget`锛岄€夋嫨閫€鍖栦负鍏ㄩ€夛紝鍥犳 P3 鐢?dense causal 宸查獙璇佺殑缁撹涓庡弬鑰冧竴鑷达紱>2048 蹇呴』瀹炵幇涓婇潰鐨勭█鐤忚矾寰勩€?
- 寮曟搸渚х己鍙ｏ細娌℃湁绋€鐤忛€夋嫨娉ㄦ剰鍔涚畻瀛愶紙`include/ninfer/ops/softmax_attention.h` 鍙湁 dense causal / cached / context锛夛紱闇€瑕佹柊澧烇紙a锛塸ool padding+mean 涓?group-skip 鐨勫帇缂╂€侊紙bf16 kv + fp32 鐘舵€侊級銆?b) 姣?query 鐨?top-k锛坘 鈮?512锛屽叏 1M 涓婁笅鏂囦笅鍊欓€?262144 涓?pool锛夈€?c) 浠?index 鍒楄〃涓鸿緭鍏ョ殑 gather-attention銆俰ndexer 鐨?`query/key` 鏉冮噸宸茬粦瀹氥€?

绠楀瓙灞傚凡钀藉湴锛坄include/ninfer/ops/indexer.h`锛宍src/ops/{kernel,launcher,wrapper}/indexer*`锛宍tests/ops/test_indexer.cpp`锛夛細

- `indexer_cos_sin(positions, theta, rotary, cos, sin)`锛歚cos/sin` 涓?`[rotary, T]` FP32銆佷袱鍗婇噸澶嶃€?
- `indexer_copy_columns`銆乣indexer_group_mean`锛坧ool 鍧囧€硷級銆乣indexer_rope_apply`锛坧artial rotary锛岄潪鏃嬭浆浣嶆嫹璐濓級銆?
- `indexer_scores(q, k, scores, heads, head_dim, scale)`锛歚relu(危_heads q路k)路scale`锛宍[groups, T]` FP32銆?
- `indexer_topk(scores, k, selection)`锛氭瘡 query 鍙?top-k pool锛坄k 鈮?1024`锛屾彃鍏ユ帓搴忥紝绋冲畾 tie-break锛夛紝`[k, T]` I32銆?
- `indexer_group_mean_f32`锛歝os/sin 琛ㄧ殑 FP32 pool 鍧囧€笺€?
- `indexer_norm_rope(x, weight, cos, sin, heads, rotary, eps, out)`锛氶€?head 鐨?unit-offset RMSNorm + partial rope锛坕ndexer 鐨?q/k 閮界敤瀹冿級銆?
- `indexer_topk_masked(scores, positions, ratio, k, selection)`锛氬彧鍦ㄥ疄闄呬綅缃凡瀹屾垚锛坄p*ratio+ratio-1 鈮?position`锛夌殑 pool 閲岄€?top-k锛宍-1` 濉厖锛屽搴斿弬鑰冪殑 `complete_groups` 璇箟銆?
- 鍏ㄩ儴鎸?**token-major**锛坄token*channels+channel`锛夊竷灞€锛沗ninfer_indexer_ops_test` 浠?FP64 oracle 瑕嗙洊 9 涓畻瀛愬苟閫氳繃锛坄OK indexer`锛夈€?

妯″瀷鎺ョ嚎寰呭仛锛屾寜浠ヤ笅椤哄簭锛?

1. `SequenceState::indexer` 鎸佹湁鍘嬬缉 key 缂撳瓨锛坄[head_dim, T/ratio]` bf16锛変笌璺?chunk 鐨?tail锛堚墹3 token 鐨?`(k, cos, sin)`锛夛紝prefill 姣?chunk 澧為噺鍘嬬缉锛沗indexer_copy_columns` 璐熻矗鎶?chunk 鍐?key 鎷疯繘缂撳瓨骞朵繚鐣?tail銆?
2. 姣忎釜 full-attention 灞傦細`linear` 寰楀埌 `qk`锛坄[640,T]`锛夛紝鎷?q/k 鈫?`q_layernorm`/`k_layernorm`锛坲nit offset锛夆啋 `indexer_rope_apply` 鈫?`indexer_scores` 鈫?`indexer_topk` 鈫?灞曞钩鎴愮墿鐞?token 绱㈠紩锛坱ail 杩藉姞 + `-1` 濉厖锛夈€?
3. 绋€鐤忔敞鎰忓姏锛氭柊澧?gather 鐗堟湰锛堟寜 `selection[rank,t]` 鍙?K/V 琛屽仛 score/softmax/reduce锛沗-1` 琛屾潈閲嶄负 0锛夛紝鍏堝湪 4096-token tiny2 涓婂 HF 鍙傝€冮獙璇侊紝鍐嶅垏 35B銆?
4. ~~绉婚櫎 P4 鏈熼棿涓存椂鍔犲洖鐨?`NINFER_DUMP_LOGITS`銆倊~锛堝凡浜?P4 鏀跺熬瀹屾垚锛歚NINFER_DUMP_*`/`NINFER_FORCE_*`/`NINFER_PROBE_SPARSE` 涓?`sparse_probe.h` 鍏ㄩ儴鍒犻櫎锛屾竻鐞嗗悗 4096-token 绋€鐤忎粛鏄?cosine 0.9998銆乤rgmax 172564銆傦級
- **selection 鎺ョ嚎锛?026-12-06锛?*锛歚execution/indexer.{h,cpp}`锛坄linear` + `indexer_cos_sin`/`indexer_norm_rope`/`indexer_group_mean`/`indexer_group_first`/`indexer_scores`/`indexer_topk_masked`/`indexer_selection`锛夊湪 prefill 鐨勬瘡涓?full-attention 灞傝皟鐢紱`SequenceState::indexer`銆乣PrefillContext::indexer`銆乣TextContext::set_indexer_sequence` 涓茶捣璺?chunk 鐨勫帇缂╅敭 cache 涓?tail銆俤ense attention 浠嶇敤浜?鈮?048锛沢ather 绋€鐤忔敞鎰忓姏寰呮暟鍊煎榻愬悗鎺ュ叆銆?
- **鏁板€煎樊寮傚畾浣嶏紙48-token锛宼iny2锛?*锛歟ngine `cos` 琛ㄤ笌鍙傝€冮€愬厓绱犱竴鑷达紙cos=1.0000001锛夛紱k 鑼冩暟涓€鑷达紙11.316 vs 11.314锛変絾 cos鈮?.83锛?*Q 鎶曞奖锛坄linear(mixed, attention/indexer/query)`锛夊畬鍏ㄥ涓嶄笂**锛坰td 0.030 vs 鍙傝€?0.370锛宑os鈮?锛夛紱鍚屼竴 q8 鏉冮噸浠?artifact 鍙嶉噺鍖栧悗涓?HF fp32 cos=1.000銆俙attention/key`锛坣=128,k=2048,t=48锛夊熀鏈纭€?`attention/query`锛坣=512,k=2048,t=48锛夊け璐ワ紝**鎬€鐤?q8 GEMM 鍦?n=512/k=2048/t=48 鏈夊舰鐘惰鐩栫己鍙?*锛涗笅涓€姝ョ粰 `tests/ops` 澧炲姞璇ュ舰鐘剁殑鐙珛 oracle 鐢ㄤ緥銆?
- 涓存椂璋冭瘯锛圥4 鏀跺熬鍓嶅垹闄わ級锛歚execution/indexer.cpp` 鐨?`NINFER_DUMP_SCORES` 涓?`q_raw.bin`/`mixed_in.bin`/`wdbg.bin`锛沗text.cpp` 鐨?`NINFER_DUMP_SELECTION`銆?
- **2026-12-06 澶嶆牳**锛歚tests/ops/linear/test_q8_a16.cpp` 澧炲姞 `n=512,k=2048` 鍑犱綍骞跺叏缁匡紙`OK Q8_A16 Linear`锛夛紝鎺掗櫎 q8 GEMM 褰㈢姸缂哄彛锛涙鍓?indexer 鐨?Q 鎶曞奖寮傚父瀹炰负璋冭瘯浠ｇ爜婕忔帀浜?`ops::linear` 璋冪敤锛堝凡淇锛夈€俥ngine 鐨?indexer rope 鍏紡缁忛€愬厓绱犲鏍镐负 `rotate_half` 鍓?32 瀵癸紙`out[:32]=x[:32]路cos鈭抶[32:64]路sin`锛夛紝涓?engine 杈撳嚭 cos=1.0000銆傚綋鍓嶅墿浣欏樊寮傦細engine 鐨?pre-norm Q 鏂瑰悜涓庡弬鑰?pre-rope Q 浠?0.68銆佽寖鏁?4.2 vs 11.3锛岃鏄?**engine 浼犵粰 indexer 鐨?hidden 涓庡弬鑰冪殑 mixer 杈撳嚭涓嶄竴鑷?*锛堟垨鍙傝€冭褰曠殑鏄綊涓€鍖栧悗鐨?q锛夛紱涓嬩竴姝ョ粰鍙傝€冭剼鏈姞 indexer 杈撳叆鐨勬崟鑾峰苟涓?engine 鐨?`mixed_in` 閫愬厓绱犳瘮杈冦€?

- **selection 绔埌绔獙璇侊紙2026-12-06锛?*锛?024-token 鍗?chunk 涓?1110-token 璺?chunk锛?024+86锛夌殑 indexer `scores`/`selection` 涓?HF 鍙傝€冮€愬厓绱犱竴鑷达紙scores cosine 0.99988 / 0.99989锛泂election 1024/1024銆?6/86 琛屽叏绛夛紝鍚?tail 瑙勫垯涓?`-1` 濉厖锛夈€傛鍓?0.867 鐨勫亸宸潵鑷?dump 缂哄皯 `cudaDeviceSynchronize()` 鐨勭珵鎬佽鏁帮紙璇诲埌浜?scores 鍐欏叆鍓嶇殑鏃х紦鍐插尯锛夛紝涓嶆槸绠楁硶闂锛沗mixed_in`銆乣query`銆佸帇缂?`key` 鍧囧凡鍗曠嫭瀵归綈锛坈os 0.9999鈥?.0锛夈€傚墿浣?P4 宸ヤ綔锛氭妸 `selection` 鎺ュ叆 gather 寮忕█鐤忔敞鎰忓姏锛?2048 token 鏃舵浛鎹?dense causal锛夛紝骞跺湪 4096-token tiny2 涓婂仛鏈€缁堢瓑浠烽獙璇併€?

- **P4 瀹屾垚锛?026-12-06锛?*锛歡ather 绋€鐤忔敞鎰忓姏绠楀瓙 `ops::sparse_attention` + `ops::kv_cache_append`锛坄include/ninfer/ops/sparse_attention.h`銆乣src/ops/{kernel,launcher,wrapper}/sparse_attention*`銆乣tests/ops/test_sparse_attention.cpp`锛夋帴鍏?`attn_mix`锛歚groups > budget/ratio` 鏃舵寜 indexer 閫夊嚭鐨勭粷瀵?KV 浣嶇疆鍋?softmax 鑱氬悎骞惰烦杩?`-1`锛屸墹2048 浠嶈蛋 dense銆倀iny2 涓?HF 鍙傝€冪殑鏈€缁堢瓑浠凤細
  - 2052 token锛堢涓?chunk 4 token锛岄娆¤Е鍙戠█鐤忥級锛歭ogits cosine **0.99984**锛宎rgmax 234888 涓€鑷达紱
  - 3072 token锛堢涓?chunk 1024 token锛夛細**0.9998**锛宎rgmax 234888 涓€鑷达紱
  - 4096 token锛?*0.9998**锛宎rgmax **172564** 涓庡弬鑰冧竴鑷淬€?
- **鍏抽敭鏍瑰洜锛圴 骞抽潰绮惧害锛?*锛歚KvCacheStorage::BFloat16` 涓?KV cache 鐨?K 骞抽潰鏄?**bf16**銆乂 骞抽潰鏄?**fp16**锛坄src/core/paged_kv_storage.h:66-70` 鐨?`{BF16, 鈥? {FP16, 鈥}`锛夈€傜█鐤忚矾寰勬渶鍒濇妸 V 涔熸寜 bf16 璇诲啓锛屽鑷?dense chunk 鍐欏叆鐨?V 琛岃浠?bf16 瑙ｉ噴锛堝€煎煙/灏炬暟涓?fp16 鐨勪綅鍨嬶級锛岀█鐤忔敞鎰忓姏杈撳嚭閫€鍖栦负杩戜技鍧囧寑骞冲潎锛坾a|鈮? vs dense 鈮?0锛夛紝dense/绋€鐤忔贩鍚堟椂 cosine 鎺夊埌 0.27鈥?.71锛涙妸 append 鏀逛负 `__float2half_rn`銆佽鍙栨敼涓?`__half2float` 骞惰 wrapper 鏍￠獙 `k_pages=BF16 / v_pages=FP16` 鍚庡叏閮ㄩ€氳繃銆傚叏绋€鐤忥紙`NINFER_FORCE_SPARSE`锛夎矾寰勬鍓嶆甯革紝姝ｆ槸鍥犱负璇诲啓涓や晶鍚屼负 bf16 璇敤鑰屼簰鐩歌嚜娲姐€?


## 11.6 P5锛圡TP锛夌幇鐘?

MTP 宸插湪 35B 鍒跺搧涓婃墦閫氾細`--spec mtp` 鑳藉姞杞?`mtp/*` 缁戝畾銆佽鍒?stem 宸ヤ綔鍖恒€佸湪楠岃瘉鎵规涓婅窇 Qwen4 stem锛坄hidden_norm(8192) 鈫?hyper mixer 鈫?fc_hidden` + `embedding_norm 鈫?fc_embedding`锛夈€佸湪鑽夌鎵规涓婅窇 MTP 灞傦紙鑷繁鐨?attn/mlp hyper 杩炴帴 + QSA + MoE锛屾湯灏?`mtp/hyper/mixer` collapse銆佹棤 final norm锛夛紝骞朵负楠岃瘉鎵规鍋?PLE staging锛坆atch=1锛夈€?

鐜扮姸锛?*鑽夌鎺ュ彈鐜囦负 0**锛坘=1 涓?k=4 閮芥槸 0/14銆?/18锛夛紝鑰岀敓鎴愭枃鏈笌闈炴姇鏈轰竴鑷粹€斺€旇鏄庨獙璇佽矾寰勬湰韬笉鏀瑰彉鐩爣閲囨牱锛屼絾 MTP 澶寸粰鍑虹殑鑽夌 token 涓庣洰鏍囦笅涓€涓?token 涓嶄竴鑷淬€傚凡鎺掗櫎锛歴tem 鐨勫娈嬪樊璺緞锛堢敤 collapse 鍚庣殑 hidden 鐩存帴杩?`fc_hidden` 鐨勫彉浣撳悓鏍?0%锛夈€丮TP 鎶曞奖锛堝洓琛岃矾寰勶級銆佽緭鍏ュ祵鍏ャ€侀獙璇?PLE staging銆傚墿浣欏彲鐤戠偣闆嗕腑鍦?MTP 灞傜殑娉ㄦ剰鍔涙帺鐮?浣嶇疆銆丮oE 璺敱鎴?proposal 澶淬€傚弬鑰冨疄鐜帮紙`D:\TMP\qwen4_modeling.py`锛変笉鍚?MTP锛屾湰鍦版病鏈?MTP 鏁板€?oracle锛屽洜姝よ椤圭暀寰呭悗缁敤鐪熷疄 MTP 鏉冮噸鍋氳涓洪獙璇併€?

璋冭瘯鏈熶复鏃舵墦鍗帮紙`[dbg] stem/鈥銆乣mtp-core enter`锛変粛鍦ㄦ爲涓紝涓嬩竴娆℃敼鍔ㄥ墠鍒犻櫎銆?


## 11.7 P6锛?M 瀹归噺锛夌幇鐘?

P6 鐨勮繍琛屾椂璇佹嵁锛坱iny2 鍒跺搧锛屽崟璇锋眰銆乪ager decode锛夛細

- **1M 瑙勫垝**锛氭妸 tiny2 鐨?`max_position_embeddings` 璁句负 1048576 骞堕噸鏂拌浆鎹紙`tiny2m.ninfer`锛夊悗锛宍--max-context 1048576` 姝ｅ父瑙勫垝骞跺垎閰?KV锛歚KV capacity 1048576`銆乣KV capacity headroom 0 B`锛?-token prompt 鐢熸垚 4 token銆侀€€鍑虹爜 0锛屾病鏈夎秺鐣屾垨婧㈠嚭銆?
- **30k 鎻愮ず**锛?0000 prompt tokens / 4 generated锛宲refill 3.23k tok/s锛宒ecode 407 tok/s锛宍KV capacity 32768`銆?
- **100k 鎻愮ず**锛?00000 prompt tokens / 4 generated锛宲refill 2.56k tok/s锛堢害 39 s锛?8 涓?1024-token 鍒嗗潡锛岀 3 鍧楄捣璧?QSA 绋€鐤忛€夋嫨锛夛紝decode 330 tok/s锛岄€€鍑虹爜 0锛宍KV capacity 131072`銆?

杩欒鏄庡垎鍧?prefill銆佽法鍧?KV/PLE/绱㈠紩鍣ㄧ姸鎬併€?M 浣嶇疆瀹归噺鍦ㄨ繍琛屾椂鏄嚜娲界殑銆?026-12-06 宸叉妸 `indexer_topk_masked` 鐨勯€愯鎻掑叆寮?top-k锛坄O(rows 路 capacity 路 k)`锛夋崲鎴?radix-select + bitonic 鏀跺熬锛?-bit 浣嶅鍒?8 瓒熼€夐槇鍊硷紙姣忚稛姣忚鍙壂涓€閬嶅€欓€夋睜锛夛紝鍐嶆寜鈥滃垎鏁伴檷搴忋€佺储寮曞崌搴忊€濇帓搴忚緭鍑猴紝淇濇寔寮曟搸鏃㈡湁鐨?rank 椤哄簭濂戠害锛坄tests/ops/test_indexer.cpp` 瑕嗙洊 mask/ratio/鎺掑簭锛夈€?00k prompt 鐨?prefill 浠?2.56k tok/s 鎻愬崌鍒?2.83k tok/s锛?10%锛夛紝4096 token 绋€鐤忚緭鍑轰粛涓庡弬鑰冧竴鑷达紙` presta`锛屽弬鑰?argmax 172564锛夛紝30k/100k 鐨勬纭€т笌瀹归噺涓嶅彈褰卞搷锛涜嫢 1M 鍏ㄩ噺浠嶆槸鐑偣锛屼笅涓€姝ユ槸鎶婅瘎鍒嗗垎鍧楀悎骞跺悗鍐嶅仛涓€娆￠€夋嫨銆?

> 娉細`tiny2`/`tiny2_fused` 鐨?`max_position_embeddings` 宸叉敼涓?1048576 浠呯敤浜庡閲忛獙璇侊紱鐪熷疄 35B 鍒跺搧鐨勫師鐢熺獥鍙ｆ湰鏉ュ氨鏄?1048576銆?


### 11.8 P5 鑽夌鎺ュ彈鐜囷紙2026-12-06锛?

- 鍙傝€冨疄鐜帮細vLLM `vllm/models/qwen4_exp/nvidia/mtp.py` 涓?`hyperconnection.py`銆侻TP 鐨?`hidden_states` 鏄富骞?*瀹芥畫宸?*锛坄T, hc*H`锛夛紱`pre_fc_norm_hidden` 鏄?8192 鐨勬暣娈?RMSNorm锛屼箣鍚庢寜 HC 鍒嗘敮鍒嗗埆杩囧叡浜殑 `fc_hidden`锛沞mbedding 鍒嗘敮涓?`pre_fc_norm_embedding -> fc_embedding -> prev_block_output`锛涗袱鑰呬互 `hidden + block_output` 缁勫悎杩涘叆 attn/mlp 鐨?hyper 杩炴帴锛涙渶鍚庣敱 `hyper_connection_mixer` 鍗曠嫭 mix 鍑?LM head 鐨勯噰鏍峰垪锛屼笅涓€杞崏绋夸娇鐢?mixer 涔嬪墠鐨勫娈嬪樊銆?
- 钀藉湴锛歚mtp_forward_stem`銆乣mtp_forward_hyper`銆乣mtp_prefill_chunk` 宸叉寜涓婅堪璇箟閲嶅啓锛宍workspace::mtp_hyper_roots` 鎻愪緵瀹芥畫宸?閲囨牱鍒楃紦鍐诧紱涓诲共鍦?`run_layers` 鏈熬淇濈暀鏈€缁?mixer 涔嬪墠鐨勫娈嬪樊銆?
- 璇佹嵁锛?5B 涓?`--spec mtp --draft-tokens 4` 鐨勬帴鍙楃巼涓?45%锛坄6,1,1,1`锛夛紝`--draft-tokens 1` 杩炵画澶氳疆 100%锛沗--draft-tokens 1` 鐨?16-token 澶嶈窇涓庝笉鎶曟満**閫愬瓧鑺備竴鑷?*锛堝惈 75% 鎺ュ彈鐜囩殑 prompt锛夈€?
- 宸茬煡杈圭晫锛歚The capital of France is` 鐨勭 7 涓?token 鍦ㄥ弬鑰冧笅 top-2 浠呭樊 0.125锛坆f16 ulp 绾?0.0078锛夛紝鎶曟満璺緞鍙兘閫変腑娆′紭 token鈥斺€旇繖鏄簿搴﹀钩灞€锛屼笉鏄姸鎬侀敊璇€?
- 璋冭瘯閽╁瓙宸插叏閮ㄥ垹闄わ紙`NINFER_DUMP_*`銆乣[plecv]` / `[plerec]`锛夛紝鏋勫缓涓?`ninfer_*_test` 鍏ㄧ豢銆?
- **proposal 澶达紙`--lm-head-draft`锛?*锛氬埗鍝佸師鏈病鏈?`text.proposal`锛屽紩鎿庤鍒掓椂鎶?`selected proposal head is absent from artifact`銆傝浆鎹㈠櫒 `tools/convert/proposal.py` 鐨?`add_proposal` 鑳芥寜 `(token,count)` 棰戠巼琛ㄧ敓鎴?indexed 鐭悕鍗曞ご锛涙湰娆＄敤 `--proposal --proposal-rows 131072`锛坄q4_g64_fp16` 澶?+ `proposal/token_ids` int32锛夐噸鏂拌浆鎹紝鍒跺搧鐢?44 434 484 736 B 鍙樹负 44 577 615 360 B锛堟柊澧?2 涓?tensor锛夈€俙--spec mtp --lm-head-draft --draft-tokens 4` 瀹炴祴 20 drafted / 9 accepted锛?5%锛屼笌瀹屾暣 LM head 鎸佸钩锛夛紱launcher 鐨?`ArtifactInfo.proposal` 鑷姩璇嗗埆骞跺惎鐢ㄨ閫夐」銆?
- **`--ngram chain`**锛氬紩鎿庝晶 Qwen4 涓?Qwen3.8 鍏辩敤瀹炵幇锛坄ngram_pool` / `ngram_policy`锛宒ecode 姣忚疆 observe + chain锛夈€傞粯璁?`--ngram-n 8` 鍦ㄧ煭 prompt 涓婃病鏈夊懡涓紝鎵€浠ユ棭鏈熸樉绀?0锛涚敤閲嶅鍙ワ紙`The capital of France is Paris. The capital of France is`锛夐厤 `--ngram-n 2 --ngram-min 1` 瀹炴祴 `ngram drafted 10 / accepted 6`锛堝悓杞?MTP 46.9%锛夈€俢hain 鐨勮涔夋槸銆孧TP 鑽夌 + 鍘嗗彶 n-gram 缁啓銆嶏紝鍙湁鑽夌/鍘嗗彶閲屽嚭鐜伴噸澶嶇墖娈靛悗鎵嶄細浜х敓鎵╁睍锛岃繖鏄璁¤涓鸿€岄潪 Qwen4 缂洪櫡銆?
- 鍒跺搧涓庡彂甯冿細proposal 鐗堝凡鍚堝苟涓哄崟鏂囦欢骞舵浛鎹?`out/qwen4_35b_a3b_q4e_q8.ninfer`锛孲HA-256 `5dc5b396b0d2f9e7f9a5217454b556f80c00375ab05bbf1505e758ed4241cf2e`锛汻EADME锛堢粍浠?鏍煎紡/鐢ㄦ硶/瀹炴祴锛夈€乣SHA256SUMS`銆乴auncher 妗ｆ涓?`docs/launcher.md` 鍚屾鏇存柊锛屾彁浜?`0d7c9e16`銆?
- **瑙嗚缁勪欢妯″瀷鏍囩淇**锛歈wen4 杞崲鍣ㄥ鐢ㄤ簡 Qwen3.5 鐨?vision 鏋勫缓鍣紝鍒跺搧 `vision.config.model_type` 琚啓鎴?`qwen3_5_moe_vision`锛屽鑷?`--vision` 鍚姩鎶?`Qwen4 config: unknown Vision model_type`銆傚凡鍦?`tools/convert/qwen4_moe.py` 閲屾妸璇ュ瓧娈垫敼鍐欎负 `qwen4_moe_vision`锛堣瑙夊鐨勬暟瀛︿笌 Qwen3.5 鍏辩敤锛屼粎鏍囩涓嶅悓锛夛紝骞跺宸插彂甯冨埗鍝佸氨鍦颁慨姝ｇ洰褰?JSON锛? KB 涔嬪鍙樊 2 瀛楄妭锛屾潈閲嶄笉鍙橈級锛屾柊 SHA-256 鍗充笂琛岀殑 `5dc5b396鈥銆傚悓鏃?`src/models/qwen4_moe/program/planning/startup.cpp` 澧炲姞鏍￠獙锛歈wen4 鐨?KV 鍙帴鍙?`--kv-dtype bf16`锛堢█鐤?attention 鐨勭紦瀛樻槸 bf16 K + fp16 V锛夛紝鍏朵粬妗ｄ綅鍦ㄥ惎鍔ㄦ湡鎶?`Qwen4 sparse attention stores K as bf16 and V as fp16; use --kv-dtype bf16`銆?

### 11.9 闃舵鐘舵€佹眹鎬伙紙2026-12-06锛?

| 闃舵 | 鐘舵€?| 璇佹嵁 |
|---|---|---|
| P0 鏋舵瀯/config/楠ㄦ灦/杞崲鍣?鍓嶇/1M 瑙ｈ€?| 瀹屾垚 | `ninfer_qwen4_config_test` `ok`锛沗max_position_embeddings` 1048576 淇濈暀涓斾笌杩愯鏃朵笂涓嬫枃瑙ｈ€?|
| P1 鍒跺搧涓庡姞杞?| 瀹屾垚 | 鍗曟枃浠?44.58 GB锛?318 瀵硅薄锛夛紱璁惧鏉冮噸 20.0 GiB锛屽姞杞?4.5 s锛垀4.4 GiB/s锛夛紱text/vision/mtp 缁勪欢榻愬叏 |
| P2 / P2b 瓒呰繛鎺ヤ笌 PLE | 瀹屾垚 | tiny2 閫愬眰瀵圭収 cosine鈮?.0锛汸V 灞?token-major 涓夌畻瀛?`OK ple`/`OK hyper`锛汸LE host 琛?staging 璺ㄥ潡涓€鑷?|
| P3 绋犲瘑 QSA 绛変环 | 瀹屾垚 | tiny2 1110-token 璺ㄥ潡 logits cosine 0.99982锛?048 绋犲瘑 0.99979 |
| P4 绋€鐤?QSA/绱㈠紩鍣?| 瀹屾垚 | 2052/3072/4096-token cosine 0.9998锛坅rgmax 涓?HF 涓€鑷达級锛涢€夋嫨琛?1024/1024銆?6/86 琛岄€愬厓绱犱竴鑷?|
| P5 MTP | 瀹屾垚 | `--spec mtp` 绔埌绔棤鎹燂紱鎺ュ彈鐜?75%-100%锛坉raft=1锛?45%锛坉raft=4锛夛紱浠呭墿 bf16 骞冲眬瀵艰嚧鐨勫熬閮?token 宸紓锛埪?1.8锛?|
| P6 1M 瀹归噺 | 瀹归噺楠岃瘉瀹屾垚 | `--max-context 1048576` 瑙勫垝鎴愬姛锛?00k prompt prefill 2.83k tok/s銆乨ecode 330 tok/s锛泃op-k 宸叉崲 radix-select锛?M 鍏ㄩ噺鍚炲悙浠嶅緟瀹炴祴锛?|
| P7 涓撳 host 椹荤暀 | 鏆傚仠 | 鎸夌敤鎴疯姹傛殏鍋滐紱鍙鎬с€侀毦鐐广€佷紶杈?鏄惧瓨棰勭畻銆佸垎闃舵璁″垝涓庨獙璇佸彛寰勮 搂10.8 |

澶嶇幇鍛戒护锛圥owerShell锛宍ninfer.exe` 涓嶆槸 `infer.exe`锛夛細

```powershell
$env:TEMP='E:\workspaces\ai\ninfer-sm89-windows\out\qwen4-35b-a3b\tmp'; $env:TMP=$env:TEMP
& ".\build-4080s\apps\ninfer.exe" out\qwen4_35b_a3b_q4e_q8.ninfer --prompt 'The capital of France is' `
    --max-context 256 --kv-dtype bf16 --max-new 8 --greedy --spec mtp --lm-head-draft --draft-tokens 4
& ".\build-4080s\apps\ninfer.exe" out\qwen4_35b_a3b_q4e_q8.ninfer --prompt 'The capital of France is Paris. The capital of France is' `
    --max-context 256 --kv-dtype bf16 --max-new 16 --greedy --spec mtp --lm-head-draft --ngram chain --ngram-n 2 --ngram-min 1
```

鏋勫缓涓庢祴璇曪細`cmd /c out\qwen4-35b-a3b\build_stage.cmd`锛堝紩鎿庯級銆乣build_dev.cmd`锛堟祴璇曟爲锛夛紝
娴嬭瘯浜岃繘鍒朵负 `build-dev\tests\ninfer_ple_math_test.exe` 绛夈€?

---

## 12. 褰撳墠瀹炵幇鐘舵€侊紙2026-12-07 鏀跺熬锛屽彇浠?搂11.x 鐨勮繃绋嬭褰曪級

### 12.1 闃舵鐘舵€?

| 闃舵 | 鐘舵€?| 涓昏璇佹嵁 |
|---|---|---|
| P0 鏋舵瀯/閰嶇疆/杞崲鍣?鍓嶇/浣嶇疆瀹归噺瑙ｈ€?| 瀹屾垚 | `ninfer_qwen4_config_test`锛沗max_position_embeddings=1048576` 涓嶈澶规柇 |
| P1 鍒跺搧涓庡姞杞?| 瀹屾垚 | 44 577 615 360 B 鍗曟枃浠讹紝SHA-256 `5dc5b396鈥1cf2e`锛?0.0 GiB 璁惧鏉冮噸 |
| P2 瓒呰繛鎺?+ PLE | 瀹屾垚 | `ninfer_hyper_test`銆乣ninfer_ple_math_test`锛涗富鏈鸿〃 21.76 GB 甯搁┗ |
| P3 绋犲瘑 QSA 绛変环 | 瀹屾垚 | 鈮?048 涓庡弬鑰冨悓涓€鏁板锛堥€夋嫨閫€鍖栦负鍏ㄩ€夛級 |
| P4 绋€鐤?QSA/绱㈠紩鍣?| 瀹屾垚 | prefill 2052/3072/4096 token 涓?HF cosine 0.9998锛?080/86 琛岄€夋嫨琛ㄩ€愬厓绱犱竴鑷?|
| P5 MTP | 瀹屾垚 | `--spec mtp` 绔埌绔棤鎹燂紱鎺ュ彈鐜?47 %锛坉raft=3锛?|
| P6 1M 瀹归噺 | 瀹归噺鍙敤锛屾€ц兘鏈疄娴?| `--max-context 1048576` 鍙鍒掞紱1M 浠嶉渶 FP8/INT8 KV |
| P7 涓撳 host 椹荤暀 | 鏆傚仠 | 搂10.8 |

### 12.2 鏈疆淇锛堥兘鏈夊疄娴嬪鐜帮級

| 闂 | 鏍瑰洜 | 淇硶 |
|---|---|---|
| **鍓嶇紑澶嶇敤缁撴灉涓庡喎鍚姩涓嶄竴鑷?* | 鈶?`IndexerSequence`锛堝帇缂╅敭/灏鹃儴锛変笌 `PleRuntime`锛坈onv 鍘嗗彶锛変笉闅?checkpoint 璧帮細鍥炴敹鐨?lane 缁ф壙涓婁竴涓姹傘€乫ork 鏃朵涪澶憋紱鈶?PLE conv state 鏄?**channel-major**锛坄state[channel*9+slot]`锛夛紝鎸?token-major 鍥炲啓绛変簬杞疆 | 涓や唤鐘舵€佸悇鍔犱竴涓?32 鍒?rewind ring锛坄indexer.cpp`/`ple_stage.cpp`锛夛紱`start_sequence` 鎸?Root/绉佹湁 fork/consume 涓夌鎯呭喌澶嶄綅銆佹嫹璐濄€佸洖鍗凤紱鍥炲嵎澶辫触涓€寰嬮檷绾х瀵嗚€屼笉鏄敤閿欑殑姹犲瓙 |
| **decode 涓嶈窇绱㈠紩鍣?* | 绱㈠紩鍣ㄥ彧鍦?prefill 鍒嗘敮璋冪敤锛宒ecode/verify 钀藉埌绋犲瘑娉ㄦ剰鍔?| `run_layers` 姣忚疆锛堝惈 verify锛夐兘鍘嬬缉鏈疆鍒楀苟浜у嚭 selection锛沗attn_mix` 鍦?batch=1 鏃惰蛋 `sparse_attention`锛涙瘡杞紑澶存妸绱㈠紩鍣ㄥ洖鍗峰埌鏈疆璧风偣锛屼涪寮冧笂涓€杞鎷掔殑鑽夌 |
| **`reasoning_effort` 濂戠害涓嶅尮閰?* | 鍓嶇鏄?qwen3.5 鐨勯€愬瓧鍓湰锛屼粛鎺ュ彈 `none/minimal/medium/max` 骞跺師鏍蜂紶缁欏彧璁ゅ洓妗ｇ殑妯℃澘 | `none鈫抩ff`銆乣minimal鈫抣ow`銆乣medium鈫抙igh`銆乣max鈫抶high`锛宍off` 鐩撮€氾紙`template_contract.h`锛?|
| **宸ュ叿瀹氫箟閿簭** | 妯℃澘 `tojson` 杈撳嚭瀹㈡埛绔敭搴?| 鎸?`type, function{name, description, parameters}` 瑙勮寖鍖栧悗鍐嶆覆鏌擄紝鍏朵綑鎴愬憳淇濆簭 |
| **MTP + 澶嶇敤 500** | Qwen4 鐨?MTP stem 瑕佷富骞?**瀹芥畫宸?*锛?192锛夛紝鑰?continuation checkpoint 鍙瓨浜嗛噰鏍风敤鐨?2048 闅愮姸鎬?| 澶嶇敤鏃朵笉鍐嶈皟鐢?MTP bridge锛堜繚鐣欑户鎵跨殑 MTP frontier锛夛細鑽夌鍙奖鍝嶆帴鍙楃巼锛屾娊鏍?token 涓嶅彉 |
| **shared prefix 闈欓粯鏀圭粨鏋?* | 鍏变韩椤瑰彧淇濈暀 StateImage + KV锛孮wen4 鐨?PLE 鍘嗗彶/绱㈠紩鍣ㄦ睜瀛愭槸姣忓簭鍒楃殑 | Qwen4 涓嶅啀浜х敓 shared 鍊欓€夛紝澶嶇敤鍙蛋绉佹湁 continuation |
| launcher 棰勮 | 4080S 妗?`max_concurrency=2`锛圥LE 鍙敮鎸佸崟璇锋眰锛変笖 KV 鎸?bf16 鏀句笉涓?| 涓ゆ。骞跺彂鍥哄畾 1锛?080S 262k銆?090 65k |
| 缂哄け鐨勬祴璇?| `test_ple_hash.cpp` 鏈敞鍐岋紱閲忓寲 KV 鐨勭█鐤?gather 鏃?oracle | 娉ㄥ唽 PLE 鍝堝笇锛涙柊澧?`ninfer_qwen4_template_contract_test`銆乣ninfer_qwen4_persistent_state_test` |

### 12.3 鏂板紑鍏筹細`--qsa-dense`

Qwen4 鐨勭█鐤忛€夋嫨鏄ā鍨嬭涔夌殑涓€閮ㄥ垎锛屼絾瑕佷负瀹冩瘡灞傛瘡姝ヨ窇绱㈠紩鍣ㄣ€備袱鑰呴兘鑷唇锛?*娣风敤**鎵嶄笉涓€鑷达紙鍘熷疄鐜版槸 prefill 绋€鐤?+ decode 绋犲瘑锛夛細

| 妯″紡 | 璇箟 | 6k 涓婁笅鏂囪В鐮侊紙H20 MIG 7g 鍒囩墖锛屼粎鍙傝€冿級 |
|---|---|---|
| 榛樿锛堢█鐤忛€夋嫨锛?| 涓?checkpoint 涓€鑷?| 22.2 tok/s |
| `--qsa-dense` | 璇诲叏閮ㄥ洜鏋滄帺鐮侊紝蹇紝浣嗕笉鏄ā鍨嬬殑閫夎矾 | 79.6 tok/s |

鈮?048 token 鏃朵袱鑰呭畬鍏ㄧ浉鍚岋紙閫夋嫨閫€鍖栦负鍏ㄩ€夛級銆傞暱涓婁笅鏂囧彧鏈夌█鐤忓彲琛岋紙1M 鏃剁瀵嗘瘡 token 瑕佽 ~20 GB KV锛夛紝涓?1M 杩橀渶瑕?FP8/INT8 KV 鎵嶈寰椾笅銆?

### 12.4 宸茬煡杈圭晫

- **骞跺彂鍥哄畾 1**锛歅LE 鐨勪富鏈轰晶 n-gram staging 鍙疄鐜板崟璇锋眰锛坄batched decode input staging is not implemented`锛夈€?
- **鏃?CUDA Graph**锛歅LE 姣忚疆瑕佷富鏈轰晶鍝堝笇/鍙栬锛孮wen4 鍏ㄧ▼ eager銆?
- **shared prefix 澶嶇敤鍏抽棴**锛堣 12.2锛夛細鍚屼竴鍓嶇紑鐨勫娆¤姹備粛鑳藉懡涓鏈?continuation锛坱urn closure / long anchor锛夈€?
- **MTP + 澶嶇敤**涓嶉噸寤?draft 绐楀彛鐨?MTP KV锛屾帴鍙楃巼浼氫綆浜庡喎鍚姩锛堝疄娴嬪喎鍚姩 47 %锛夈€?
- 绋€鐤?gather 鐨勪節妗?KV 瀛樺偍鍙湪鐪熷疄鍒跺搧涓婂仛杩囩鍒扮瀵圭収锛屼粨搴撳唴鍙湁 bf16 鐨?op 绾?oracle銆?
- 娈佃惤 搂11.5/搂11.6 鐨勯儴鍒嗙粨璁哄凡琚湰杞帹缈伙紙渚嬪"decode 璧扮█鐤?gather"褰撴椂骞朵笉鎴愮珛锛夈€?

### 12.5 楠屾敹鍛戒护

```bash
# 妯″瀷灞備笌鍓嶇濂戠害
ctest --test-dir build-verify -R 'qwen4' --output-on-failure

# 绔埌绔細鍚屼竴 prompt 杩炲彂涓ゆ锛岀浜屾搴斿懡涓?turn closure 涓旇緭鍑洪€愬瓧鑺傜浉鍚?
ninfer-serve out/qwen4_35b_a3b_q4e_q8.ninfer --max-context 16384 --port 8099 --kv-dtype bf16
curl -s localhost:8099/v1/messages -H 'Content-Type: application/json' \
     -d @request.json | jq -r '.content[0].thinking'
```

### 12.6 CUDA Graph 涓轰粈涔堝 Qwen4 鍏抽棴锛屼互鍙婃墦寮€瀹冮渶瑕佷粈涔?

`startup.cpp` 閲?`use_cuda_graph = inputs.use_cuda_graph && !text.ple`锛歈wen4 鐨勬瘡涓€杞?body 閲屾湁涓ゅ
**涓绘満渚т綅缃?*锛屾崟鑾峰悗浼氳鍥哄寲锛岄噸鏀炬椂鐢ㄧ殑灏辨槸閿欑殑鍋忕Щ锛?

1. **PLE rewind ring 鐨勫啓鍋忕Щ**锛歚record_ple_history` 鐢?`start_position % 32` 绠?slot锛屽啀 `cudaMemcpyAsync`
   鍒?`history + slot * channels`銆備綅缃殢杞鍙樺寲锛屾崟鑾峰悗灏卞浐瀹氫簡銆?
2. **绱㈠紩鍣ㄧ殑杩藉姞鍋忕Щ**锛歚indexer_prefill` 鐢?`cache.groups`锛堜富鏈鸿鏁帮級鍐冲畾 `keys` 鐨勫啓鍏ュ垪銆佹墦鍒嗚寖鍥翠笌
   top-k 鐨?`top_groups`锛沗selection` 鐨勮鏁颁篃闅忓畠鍙樺寲銆?

绗?1 鏉″彧瑕佷竴涓?鐢?device 涓婄殑 position 绠?slot"鐨勫皬绠楀瓙鍗冲彲锛坄ops::scatter` 宸茶兘鎸?device 绱㈠紩鍐欏垪锛?
缂虹殑鍙槸 `pos % 32` 杩欎竴姝ワ級銆?

绗?2 鏉℃槸缁撴瀯鎬х殑锛氳鍜?llama.cpp 涓€鏍凤紝鎶婃睜鍖栭敭鏀捐繘**甯﹀浐瀹氬閲忕殑璁惧缂撳啿**锛岀敤 device 璁℃暟杩藉姞
锛坄new_pool_rep`/`scatter_pooled`锛夛紝鎵撳垎涓?top-k 閮藉鏁翠釜瀹归噺鍋氥€佸啀鐢?mask 灞忚斀鏈娇鐢ㄧ殑姹犲瓙锛?
杩欐牱鍥句笌 frontier 鏃犲叧銆俵lama.cpp 鐨?`llama-memory-hybrid-idx` 灏辨槸杩欏锛堟睜鍖栭敭瀛樺湪 KV 鐨勯澶栬閲岋紝
`kpool_row = 2: raw key | pooled key`锛夛紝骞朵笖鎶?**PLE conv 鍘嗗彶鏀捐繘 recurrent cache 鐨勪竴琛?*锛?
浜庢槸 checkpoint/绉讳綅/鎹㈠嚭鍏ㄩ兘鑷姩姝ｇ‘銆?

鏀归€犺繘搴︼紙2026-12-07锛夛細

- 宸插畬鎴愶細`ops::ple_history_record` 鐢?device 涓婄殑 position 绠?ring slot锛坄test_ple.cpp` 鏈夊洖缁曠敤渚嬶級锛?
  `rewind_indexer_sequence` 涓?`advance_ple_history` 浠?round body 鎸埌 Program锛?
  `--qsa-dense` 鐨勫紑鍏崇粓浜庝粠 `SequencePlanningInputs` 浼犺繘浜?`SequencePlanImpl`锛堜箣鍓嶆槸绌鸿浆锛夈€?
- **宸插紑鍥撅紙閮ㄥ垎锛?*锛歚use_cuda_graph` 涓嶅啀涓€寰嬫帓鏂?PLE锛屾敼鎴?绱㈠紩鍣ㄤ笉鍙備笌鏃舵墠寮€"鈥斺€斿嵆 `--qsa-dense`
  鎴?`max_context <= 棰勭畻(2048)`銆傚疄娴嬶紙27 token prompt锛?28 鏂?token锛屽悓涓€绐楀彛锛夛細
  **寮€鍥?90.2 tok/s / eager 50.9 tok/s锛?.77脳锛?*锛宍CUDA graphs ready | 9.7s`锛涘悓涓€ prompt 寮€鍥句笌
  eager 鐨?32 涓?token 瀹屽叏涓€鑷达紝1k 涓婁笅鏂囧鐢?3/3 杈撳嚭鐩稿悓銆?
- 璇曞紑鍥炬毚闇蹭簡绗竴涓湡瀹為樆濉烇細capture 鐨勬帰閽?round 娌℃湁 PlePlan锛宍text/layers/1 verify columns=1`
  鐩存帴鎶?`the round has no staged n-gram embedding`銆傚浘鐨?body 浼氬浐鍖?PLE staging 鐨?*鍦板潃**锛屾墍浠?
  杩欎簺缂撳啿蹇呴』鍦ㄥ惎鍔ㄦ湡涓€娆℃€у垎閰嶃€佸悗缁墍鏈夎疆娆″鐢ㄥ悓涓€鍦板潃锛堢幇鍦ㄥ畠浠槸 `PleRuntime` 閲岀殑
  `DeviceBuffer`锛屾寜杞鎳掑垎閰嶏級銆?
- 浠嶅緟鍋氾細PLE staging 棰勫垎閰?+ 浠?鍊熺敤"鏂瑰紡浜ょ粰搴忓垪锛涚储寮曞櫒鏀硅澶囪鏁?鍥哄畾瀹归噺/mask锛涚劧鍚庢墠鑳藉紑鍥俱€?

鍏蜂綋璁捐锛堜笅涓€姝ョ洿鎺ョ収鍋氾級锛?

1. `ProgramImpl` 鎸佹湁涓€浠?`PleScratch`锛坄embedding[embed_dim, max_round]`銆乣state[R, conv]`銆?
   `snapshot[R, conv]`銆乣record[R, max_round]`銆乣history[R, 32]`锛夛紝鍦ㄦ寔涔呭竷灞€閲屼竴娆℃€у垎閰嶏紝
   鍦板潃鍦ㄦ暣涓?Program 鐢熷懡鍛ㄦ湡鍐呬笉鍙樸€?
2. `PleRuntime` 鎶婅繖浜斾釜缂撳啿鏀规垚**闈炴嫢鏈夎鍥?*锛坄void* + bytes`锛夛紝`stage_ple` 閲岀殑
   `fill`/`copy_from_host` 鎹㈡垚 `cudaMemsetAsync`/`cudaMemcpyAsync`锛涘簭鍒楀垱寤烘椂 `bind` 鍒?
   `PleScratch`銆傝繖鏍峰浘閲屽浐鍖栫殑鍦板潃涓庢瘡杞疄闄呭啓鍏ョ殑鍦板潃涓€鑷淬€?
3. `prepare_graphs()` 閲岀粰 capture 鐢ㄧ殑 `state` 瑁呬竴浠?*鍚堟垚 PlePlan**锛歵ensor 鎸囧悜 PleScratch銆?
   `valid=true`銆乣runtime` 鎸囧悜涓€涓悎鎴愮殑 `PleRuntime`锛坄state_ready=true`锛宍history` 宸茬粦瀹氾級锛?
   杩欐牱鎺㈤拡 round 鑳借繃锛屽苟涓旀崟鑾蜂笅鏉ョ殑 body 閲屼細鍖呭惈 ring 鍐欏叆锛堝惁鍒欏鐢ㄥ湪鍥句笅浼氫涪鐜級銆?
4. 涔嬪悗鍐嶅鐞嗙储寮曞櫒锛堣涓嬶級锛屾渶鍚庢墠鎶?`use_cuda_graph` 鐨?`!ple` 鏉′欢鍘绘帀銆?

### 12.7 寮€鍥惧疄娴嬶紙H20 MIG 7g 鍒囩墖锛屽悓涓€绐楀彛閰嶅锛涚粷瀵瑰€煎彈鍏变韩鏈哄櫒骞叉壈锛屾瘮鐜囧彲鍙傝€冿級

| 涓婁笅鏂?| 妯″紡 | 鍥?| decode |
|---|---|---|---|
| 27 token | 绋犲瘑 | 寮€ | **90.2 tok/s** |
| 27 token | 绋犲瘑 | 鍏?| 50.9 tok/s锛?.77脳锛?|
| ~1k | 绋犲瘑 | 寮€ | **89.9 tok/s** |
| ~1k | 绋犲瘑 | 鍏?| 66.3 tok/s锛?.36脳锛?|
| 6k | 绋犲瘑 | 寮€ | **78.7 tok/s** |
| 6k | 绋犲瘑 | 鍏?| 67.9 tok/s锛?.16脳锛?|
| 6k | 绋€鐤忥紙榛樿锛?| 鍏筹紙eager锛?| 32.5 tok/s |

琛ュ厖锛歚capacity <= budget`锛堝嵆 `max_context <= 2048`锛夋椂鏁存涓婁笅鏂囨案杩滃湪棰勭畻鍐咃紝绋€鐤忛€夋嫨蹇呯劧淇濈暀鍏ㄩ儴
鍥犳灉鍓嶇紑锛屽洜姝?*绋犲瘑涓庣█鐤忔槸鍚屼竴濂楁暟瀛?*銆傝繖绫婚儴缃茬幇鍦ㄧ洿鎺ヨ蛋绋犲瘑锛堝苟鍥犳鍙互杩涘浘锛夛紝279 token 鐨?
鍚屼竴 prompt 瀹炴祴 **85.4 tok/s锛坈ap 2048锛岀瀵?鍥撅級vs 55.7 tok/s锛坈ap 8192锛岀█鐤?eager锛?*锛岀敓鎴愮殑
6 涓?token 瀹屽叏涓€鑷淬€?

缁撹锛氱煭涓婁笅鏂囨敹鐩婃渶澶э紙姣?token 鐨?kernel 鏁板銆佸崟 kernel 鐭級锛?k 鏃舵敹鐩婅绠楀姏鎽婅杽鍒?16%銆?
绋€鐤忚矾绾夸粛 eager锛屾槸褰撳墠鏈€澶х殑缂哄彛銆?

### 12.8 涓轰粈涔堢█鐤忚矾寰勮繘鍥捐鎺ㄨ繜锛堢粨璁猴紝闄勬暟鎹級

鎸?12.8 鐨勪簲姝?+ 妲戒綅鍖?姣忓簭鍒?capture 浠讳竴鏂规閮借兘璁?>2048 鐨勭█鐤忚矾绾胯繘鍥撅紝浣嗗畠鑳芥嬁鍒扮殑涓婇檺
**浣庝簬宸茬粡浜や粯鐨勭瀵?鍥捐矾寰?*锛?

| 6k 涓婁笅鏂?| decode |
|---|---|
| 绋犲瘑 + 鍥撅紙宸蹭氦浠橈紝`--qsa-dense` 鎴?`max_context <= budget`锛?| **78.7 tok/s** |
| 绋€鐤?eager锛堝綋鍓嶉粯璁わ級 | 32.5 tok/s |
| 绋€鐤?+ 鍥撅紙浼拌涓婇檺锛岀储寮曞櫒姣忔浠嶅湪鍥惧唴鎵ц锛?| ~40鈥?5 tok/s |

涔熷氨鏄锛氳拷姹傞€熷害鐨勭敤鎴风敤绋犲瘑宸茬粡鏇村揩锛涘潥鎸佹ā鍨嬪師鐢熺█鐤忛€夎矾鐨勭敤鎴凤紝杩涘浘鍙粠 32.5 鎻愬崌鍒?
浼拌鐨?40鈥?5锛屽嵈瑕佷粯鍑?绱㈠紩鍣ㄦ睜妲戒綅鍖?+ continuation 鎵€鏈夋潈閲嶆帓"鐨勬灦鏋勪唬浠凤紙瑙佷笅锛夈€?
鎵€浠ヨ繖鏉″垎鏀妸绋€鐤忚繘鍥惧垪涓哄悗缁伐浣滐紝鑰屼笉鏄湰杞氦浠樸€?

### 12.9 绋€鐤忚矾寰勮繘鍥剧殑瀹炵幇鏂规锛堝悗缁伐浣滐級

绋€鐤忚矾绾跨殑 body 閲岃繕鍓╀笁绫讳富鏈轰晶鍙栧€硷細`cache.tail`锛?..ratio-1锛夈€乣cache.groups`锛堥殢杞闀匡級銆?
浠ュ強鐢卞畠浠畻鍑虹殑 `pools` / `tail` / `top_groups`銆備笁绫婚兘鍙互鎸?llama.cpp/vLLM 鐨勫姙娉曡澶囧寲锛?
涓?*涓嶉渶瑕佸姩鎬佸苟琛?*鈥斺€攌ernel 鐨?grid 鍥哄畾銆佸惊鐜笂鐣屼粠 device 涓婄殑璁℃暟璇汇€佽秺鐣?block 绔嬪嵆閫€鍑猴紝
浜庢槸璁＄畻閲忎粛涓庡疄闄呮睜鏁版垚姝ｆ瘮锛?

> 鏋舵瀯绾︽潫锛堟瘮涓嬮潰鐨勪簲姝ユ洿鏍规湰锛夛細鍥剧殑 kernel 鑺傜偣鍥哄寲鐨勬槸**鎸囬拡**锛岃€岀储寮曞櫒姹犳槸**姣忓簭鍒?*鐨?
> 锛坈ontinuation 澶嶇敤瑕佹眰淇濈暀搴忓垪鐨勬睜瀛愬湪琚鐢ㄥ墠涓嶈兘琚鐩栵級銆傛墍浠ヨ涔堝儚 llama.cpp 閭ｆ牱鎶婃睜瀛?
> 鏀捐繘**鎸夋Ы浣嶅鍧€**鐨勫叡浜紦鍐诧紙鍥鹃噷璇?device 涓婄殑琛屽彿锛岃€屼笉鏄寚閽堬級锛岃涔?*姣忎釜搴忓垪婵€娲绘椂鍗曠嫭
> capture** 涓€浠藉浘銆傚墠鑰呮槸姝ｇ‘鍋氭硶锛屽悗鑰呮槸鏉冨疁锛堟瘡娆℃崲搴忓垪瑕侀噸鎹?~50 ms锛夈€侾LE 娌℃湁杩欎釜闂锛?
> 鍥犱负瀹冪殑骞抽潰鏄▼搴忕骇鐨勫崟渚嬶紙骞跺彂鍥哄畾涓?1锛夈€?
>
> 涓€涓繀椤诲厛瑙ｅ喅鐨勫墠鎻愶細`prepare_graphs()` 鏋勯€犵殑 capture 涓婁笅鏂囬噷 `indexer` 鏄?`nullptr`
> 锛坄OrdinaryBatchContext{MtpBatchContext}` 鐨勬渶鍚庝袱涓瓧娈甸粯璁ゅ€兼槸 `nullptr / 0`锛夛紝
> 鎵€浠?*鎹曡幏涓嬫潵鐨勫浘閲屾牴鏈病鏈夌储寮曞櫒杩欎竴娈?*銆傝繖姝ｆ槸 `qsa_uses_indexer` 閭ｄ釜渚嬪蹇呴』瀛樺湪鐨勫師鍥?
> 鈥斺€斾笉鏄洜涓?淇濆畧"锛岃€屾槸鍥犱负鏀惧紑鐨勭灛闂村浘浼氬湪閲嶆斁鏃剁敤涓婁竴杞殑闄堟棫閫夋嫨銆傝璁╃█鐤忚繘鍥撅紝闄や簡涓嬮潰浜旀锛?
> 杩樿鍏堟妸涓€浠?*绋嬪簭绾с€佸湴鍧€鍥哄畾**鐨?`IndexerSequence`锛堟瘡灞?keys 鎸?`capacity/ratio` 棰勫垎閰嶏級
> 浜ょ粰 capture 涓婁笅鏂囷紝骞惰鐪熷疄搴忓垪澶嶇敤鍚屼竴缁勫湴鍧€锛堜笌 PLE 鐨?`PleScratch` 鍚屾牱鐨勫仛娉曪級銆?

1. `keys` 鏀规垚**鍥哄畾瀹归噺**锛歚ceil(capacity/ratio)+1`锛屽惎鍔ㄦ湡鍒嗛厤锛堜笌 PLE 鍚屾牱鐨勫仛娉曪級锛?
   `indexer_prefill` 閲屼笉鍐?grow銆?
2. 姣忓眰鍔犱竴涓?device 璁℃暟 `I32[2] = {groups, tail}`锛沗indexer_copy_columns` 澧炲姞"璁惧鍋忕Щ"鐗堟湰
   锛堟睜鍐欏叆銆乼ail 鎼繍鐢級锛宍groups`/`tail` 鐨勬洿鏂颁篃鍦ㄥ悓涓€涓?kernel 閲屽仛銆?
3. `indexer_scores` 鏀规垚 grid 瑕嗙洊鏁翠釜瀹归噺銆佹瘡鍧楀厛璇?device 涓婄殑 `groups`锛宍g >= groups` 鐨勫潡鐩存帴
   杩斿洖锛沗scores` 褰㈢姸鐢?`[capacity, tokens]`锛圱 鐢卞浘妗ｅ浐瀹氾級銆?
4. `indexer_topk_masked` 澧炲姞 `groups` 璁惧鍏ュ弬锛氬€欓€夐噷 `g >= groups` 鐨勬睜瀛愭帓闄わ紱
   `top_groups` 鍥哄畾涓?`budget/ratio`锛堜笉瓒虫椂鐢?mask 澶勭悊锛夛紝`selection` 琛屾暟鏈潵灏辨槸甯搁噺銆?
5. `rewind_indexer_sequence` 宸茬粡鏄富鏈轰晶銆佸湪 Program 閲岃皟鐢紝淇濇寔涓嶅姩锛堝畠鍦?body 涔嬪锛夈€?

鍋氬畬杩欎簲姝ユ墠鍙互鎶?`qsa_uses_indexer` 鐨勪緥澶栧幓鎺夈€佽绋€鐤忚矾绾夸篃杩涘浘锛屽苟鎸?12.6 鐨勬柟寮忛噺
鈮?k / 6k 鐨?tok/s銆?

鍘熸敼閫犻『搴忥細

1. `ops::ple_history_record`锛歞evice 浣嶇疆 鈫?slot锛屾浛浠ｄ富鏈?memcpy锛坆ody 鍏堝仛鍒颁笌 frontier 鏃犲叧锛夈€?
2. 绱㈠紩鍣ㄦ敼鐢ㄨ澶囦晶璁℃暟涓庡浐瀹氬閲忔墦鍒?mask锛沗selection` 褰㈢姸鍥哄畾涓?`budget + ratio - 1` 琛屻€?
3. 鎶?`rewind_indexer_sequence` / `history_frontier` 璁拌处浠?body 绉诲埌 Program锛堟瘡杞箣鍓?涔嬪悗锛夈€?
4. 閲嶆柊鎵撳紑 `use_cuda_graph`锛屽苟涓旀妸 `select_graph_profile` 鐨?鏈鐩栧嵆鎶?鏀规垚"鏈鐩栭€€鍥?eager"銆?

鍦ㄦ涔嬪墠 Qwen4 鍏ㄧ▼ eager锛氣墹2048 鐨勫璇濆彧宸浘甯︽潵鐨勫惎鍔ㄥ紑閿€锛岄暱涓婁笅鏂囪繕瑕佸彔鍔犵█鐤忕储寮曞櫒鐨勬瘡姝ユ垚鏈€?

### 12.10 绋€鐤?decode attention 鐨勭粨鏋勶紙鍊熼壌 Strata 鐨?`qsa_decode_attn`锛?

鎴戜滑鑷繁鍐欒繃涓夌増鎵嶆敹鏁涳紝鏈€缁堢粨鏋勪笌 Strata 鐨?decode attention 涓€鑷淬€傝涓嬫潵鍏嶅緱鍐嶈蛋寮矾锛?

| 瑕佺偣 | 閿欒鍋氭硶锛堟垜浠蛋杩囩殑锛?| 姝ｇ‘鍋氭硶 |
|---|---|---|
| block 鐨勬槧灏?| 涓€涓?block 涓€涓?(query, head) 鈫?batch=1 鏃跺彧鏈?12 涓?block锛孏PU 绌鸿浆 | 涓€涓?block 涓€涓?**(cell chunk, KV head)**锛屽潡鏁?= `ceil(cells/64) 脳 kv_heads` |
| warp 鐨勬槧灏?| 涓€涓?warp 涓€涓?head 鈫?姣忎釜 warp 鎶婃暣琛?K 璇讳竴閬嶏紝缁勫唴 4鈥?6 鍊嶉噸澶嶈 | 涓€涓?warp 涓€涓?**cell**锛氭瘡 lane 涓€娆?16 瀛楄妭 K load锛?*鍚屾椂**绠楀嚭缁勫唴鎵€鏈?head 鐨勯儴鍒嗙Н |
| query 鏀剧疆 | 姣忔浠庡叏灞€璇?| 鏁寸粍鐨?query 甯搁┗ **shared**锛坄G脳256` float = 鏈€澶?16 KB锛?|
| 褰掔害 | 姣忎釜 head 涓€娆?warp 褰掔害锛坔ead 澶氭椂褰掔害娆℃暟脳G锛?| 姣?cell 瀵?G 涓?head 鍚勫仛涓€娆?warp 褰掔害锛坈ell 澶氭椂浠嶇嚎鎬э紝浣?K 鍙涓€娆★級 |
| 褰掔害鍚庣殑鍚屾 | 姣忔 key 涓€涓?`__syncthreads()`锛?048 娆★級 | 鍙敤涓や釜 barrier锛氬垎鏁扮畻瀹屼竴涓€佸綊涓€鍖栧畬涓€涓?|
| 褰掍竴鍖?| block 绾у綊绾︼紝bl銆€ock 鍐呮墍鏈?warp 鎶㈠悓涓€鍧?shared锛堢珵鎬侊級 | **涓€涓?warp 涓€涓?head**锛宑ells 鎸?`lane` 涓?`lane+32` 瀵瑰崐鍒?|
| 鍊肩疮鍔?| 姣忎釜 head 鍗曠嫭璇?V | 绾跨▼ t 璐熻矗缁村害 t锛?*涓€娆?V 璇绘湇鍔℃暣缁?*锛坄acc[G]` 鍦ㄥ瘎瀛樺櫒锛?|
| 灏鹃儴 chunk | 鎶婃湭鍒濆鍖栫殑 shared 褰撲綔鍒嗘暟锛堟垜浠湡鐨勮俯浜嗭紝token 鍏ㄤ贡锛?| `lane < chunk_size` 涔嬪涓€寰?`-INF` |
| 鍚堝苟 | 鐢ㄥ叏灞€ head 绱㈠紩璇?partials锛堢浜屼釜 KV head 缁勮鍒?0锛?| partials 鎸?*缁勫唴灞€閮ㄧ储寮?*瀛橈紝鍚堝苟鏃?`local = h - kv*G` |

杩樻病鎶勭殑涓夌偣锛堟寜浠峰€兼帓搴忥級锛?

1. **閲忓寲 KV 鐩磋**锛歋trata 鐨?kernel 鐩存帴鎸?fp16 / int8+scale / q4_0 鐨勫竷灞€鍦ㄦ敞鎰忓姏閲岃В閲忓寲锛屼笉鍋?鍏堣В鍒?bf16 鍐嶇畻"銆傛垜浠湁 9 妗?KV 瀛樺偍锛屼絾鍙湁 bf16 璧拌繖鏉¤矾锛涘叾浣欐。璧?`sparse_attention_quant.cuh`锛屾槸鐙珛瀹炵幇銆?
2. **缂栬瘧鏈熷嚑浣?*锛歋trata 鐢?`kCompiledGeometry` 鎶?`head_dim=256`銆乣G = n_head/n_head_kv` 缂栨垚妯℃澘甯搁噺锛屾垜浠殑 `G` 杩樻槸杩愯鏈熷惊鐜彉閲忥紙`for h < group` 鏃犳硶灞曞紑锛夈€?
3. **璁惧渚ц鏁?*锛歋trata 鐨?grid 鎸夊閲忓畾銆佺湡瀹炴暟閲忎粠 `step[kStepWidth]` 璇伙紝鎵€浠?kernel 鍙互杩涘浘銆傛垜浠殑 chunk 鏁版潵鑷富鏈轰晶 `rows`锛岃繖涔熸槸绋€鐤忚矾绾夸粛涓嶈兘杩涘浘鐨勬渶鍚庝竴涓師鍥犮€?

鎬ц兘鐜扮姸锛?k 涓婁笅鏂囷紝鍚屼竴绐楀彛閰嶅锛岃繖鍙板叡浜満鍣ㄥ櫔澹?卤50%锛夛細

| | decode |
|---|---|
| 绋€鐤忥紙褰撳墠瀹炵幇锛?| 39鈥?3 tok/s |
| 绋犲瘑 + `--qsa-dense` | 73鈥?6 tok/s |

瀹炴祴姣旂巼锛坄tools/bench/qwen4_sparse_dense_sweep.py`锛屼氦鏇垮彇鏈€浼橈紱H20 MIG 鍒囩墖锛岃礋杞?30鈥?0锛夛細

| prompt token | 绋€鐤?| 绋犲瘑 | 姣旂巼 |
|---|---|---|---|
| 6,096 | 55.2 | 70.5 | 0.78 |
| 9,604 | 37.0 | 82.1 | 0.45锛堣妗ｆ槑鏄捐璐熻浇姹℃煋锛氱█鐤忓湪 6k 鏄?55銆?4k 鏄?62锛?|
| 24,011 | 62.3 | 77.6 | 0.80 |

**缁撹淇锛堥噸瑕侊級**锛氬埌 24k 涓烘**娌℃湁瑙傚療鍒颁氦鍙夌偣**銆傜█鐤忕ǔ瀹氬湪绋犲瘑鐨?0.78鈥?.80脳锛涘畠鍦?
6k鈫?4k 涔嬮棿鍩烘湰骞冲潶锛?5鈫?2锛屽櫔澹板唴锛夛紝鑰岀瀵嗕粠 70 鎺夊埌 78锛堝悓涓€鍣０锛夛紝鍥犱负绋犲瘑閭ｆ潯璺槸
GQA 鍚堝苟鐨?flash 椋庢牸 kernel銆並V 琛屽熀鏈懡涓?L2锛岃 24k 涔熸病鏈夌嚎鎬у鎺夈€?

鎵€浠ュ湪杩欏彴鏈哄櫒/杩欎釜瀹炵幇涓婏紝**`--qsa-dense` 鍦ㄦ墍鏈夋祴杩囩殑涓婁笅鏂囬噷閮芥洿蹇?*锛涚█鐤忚矾绾跨殑鐞嗙敱鏄?
**妯″瀷鍘熺敓閫夎矾鐨勪繚鐪熷害**锛屼笉鏄悶鍚愩€傝鍦ㄩ暱涓婁笅鏂囩炕鐩橈紝寰楀厛璁╃瀵嗙湡鐨勫锛堢害 50鈥?0k 浠ヤ笂锛?
鎴栬€呮洿灏忕殑 GPU/鏇寸獎鐨勫甫瀹斤級锛岃繖闇€瑕佸彟涓€娆″疄娴嬶紝涓嶈兘闈犳帹绠椼€?

**鎬庝箞娴?*锛歚tools/bench/qwen4_sparse_dense_sweep.py` 鍦ㄥ悓涓€ prompt 涓婁氦鏇胯窇涓ゆ潯璺嚎銆侀噸澶嶅彇鏈€浼橈紝
杈撳嚭姣旂巼鑰屼笉鏄粷瀵瑰€尖€斺€斿叡浜満鍣ㄤ笂鍚屼竴浠戒唬鐮?20 鍒嗛挓鍐呰兘婕?2 鍊嶏紝缁濆鍊间笉鍙惉杩愶紝姣旂巼鍙互銆?

## 13. P0 鍩虹嚎锛?080 SUPER 涓婄殑 decode/prefill 涓庣摱棰堝綊鍥狅紙2026-12-08锛?
### 13.1 鐜

- 鍗曞崱 RTX 4080 SUPER 32 GB锛坰m_89锛夛紝椹卞姩 621.47锛孋UDA 13.1锛涘叡浜闈㈡満锛屽櫔澹?卤5 %銆?- 鍒嗘敮 `analysis/qwen4-35b-a3b` @ 8ccfd8c7锛屾湰鏈洪噸缂栵細`cmake --build build-4080s --target ninfer -j 10`锛?32 targets 鍏ㄧ豢锛夈€?- 鍒跺搧 `out/qwen4_35b_a3b_q4e_q8.ninfer`锛?4 577 615 360 B锛孠V bf16锛岄粯璁ょ█鐤?QSA锛夈€?- 鍛戒护锛歚ninfer.exe <art> --messages out/p0/msgs_<n>.json --max-context 8192|32768 --kv-capacity auto --max-new 256 --greedy --print-token-ids`銆?
### 13.2 鍩虹嚎

| prompt token | prefill | decode | decode 姣?token | 搴忓垪鍐呭瓨 | KV (bf16) |
|---|---|---|---|---|---|
| 2 063 | 1.08 k tok/s | 75.0 tok/s | 13.3 ms | 147 MiB | 80 MiB |
| 4 093 | 1.09 k tok/s | 75.0 tok/s | 13.3 ms | 227 MiB | 160 MiB |
| 30 023 | 788 tok/s | 70.7 tok/s | 14.1 ms | 707 MiB | 640 MiB |

### 13.3 娑堣瀺锛? 096 token锛?
| 鍙樻洿 | decode | 璇存槑 |
|---|---|---|
| 鍩虹嚎 | 75.0 tok/s | 鈥?|
| `--spec mtp --draft-tokens 2 --lm-head-draft` | **102.5 tok/s** | 鎺ュ彈 119/258 = 46 %锛沝raft=2 姣忔 2 token锛?9.5 ms/step = 1.47脳 鍗?token 鏃堕棿 |
| `--no-cuda-graph` | 74.3 tok/s | CUDA Graph 宸插湪鐢熸晥锛宭aunch 涓嶆槸鐡堕 |
| 鐭笂涓嬫枃锛坧rompt 2 token锛屽悓浜岃繘鍒讹級 | 73.9 tok/s | 涓?4k/30k 涓€鑷?|

### 13.4 褰掑洜锛堣瘉鎹摼锛?
1. **decode 涓庝笂涓嬫枃闀垮害鏃犲叧**锛?3.9 / 75.0 / 70.7锛夆啋 绱㈠紩鍣?+ 绋€鐤忔敞鎰忓姏 + KV 璇诲湪 4k 涓婁笅鏂囦笅鍚堣 <0.3 ms/token锛?*涓嶆槸鐡堕**銆?2. **MTP draft=2 鎽婅杽鍚?+37 %**锛屼笖姣忔 2 token 鍙姳 1.47脳 鏃堕棿 鈫?姣?token 鐨勫浐瀹氭垚鏈紙40 灞備覆琛岄摼锛変富瀵硷紝鎵瑰鐞嗘憡钖勬湁闄愪絾鏈夋晥銆?3. **GPU 鍒╃敤鐜?*锛歞ecode 绐楀彛锛堟墸闄?26 s 鍔犺浇/prefill 鍚庨噰鏍凤級骞冲潎 84 %銆佸嘲鍊?94 % 鈫?涓嶆槸 host 绌鸿浆绛夊緟锛岃€屾槸鐭?kernel 閾惧崰婊?SM銆佸埄鐢ㄧ巼浣庢晥銆?4. **甯﹀鏈墦婊?*锛氭瘡 token 璇绘潈閲嶇害 0.7 GB锛?/256 涓撳 脳 40 灞?+ shared/attention/GDN锛夛紝13.3 ms 鈬?鏈夋晥甯﹀绾?53 GB/s锛?080S 宄板€?736 GB/s锛夛紱姣?token 绾?400 涓?kernel锛?0 灞?脳 ~10锛汳oE decode 涓?router/topk/gate_up/down 鍥涗釜 kernel锛宍src/ops/wrapper/sparse_moe.cpp:266-271` 姣?token 涓€娆★級锛屽嵆姣?kernel 绾?33 碌s銆?5. 缁撹锛?*鐡堕鏄?40 灞備覆琛岀殑鈥滃皬 kernel + 渚濊禆閾锯€?*锛岃€岄潪甯﹀鎴栫畻鍔涘嘲鍊笺€備笌 Strata 鐨勮瀵熶竴鑷达細瀹冪殑浼樺寲闆嗕腑鍦ㄨ瀺鍚堬紙灞傚唴 shortcut銆佹敞鎰忓姏+MLP 鍚堝苟锛夈€佹壒澶勭悊锛圡TP 鎽婅杽锛夊拰涓撳骞惰锛圕PU 灏卞湴绠楋級銆?
### 13.5 profiler 闄愬埗

- `ncu` 闇€瑕佺鐞嗗憳鏉冮檺锛堟湰鏈洪潪鎻愭潈锛宍ERR_NVGPUCTRPERM`锛夛紱`nsys` 2026.3.2 娉ㄥ叆鍚?app 宕╂簝锛?xE06D7363锛夛紝2023.4.4 鍙傛暟瑙ｆ瀽澶辫触銆?- 浠ヤ笂缁撹鐢?GPU 鍒╃敤鐜囬噰鏍?+ 娑堣瀺 + 浠ｇ爜璺緞璁℃暟浜ゅ弶楠岃瘉锛涙湁 ncu 鏉冮檺鐨勬満鍣ㄤ笂搴旀寜 kernel 澶嶆牳 搂13.4 绗?4 鏉★紙棰勬湡锛歁oE decode 4 kernel 鍗?decode 鐨?~70 %锛夈€?
### 13.6 涓?Strata 鍙傝€冨€肩殑閲忕骇瀵规瘮锛堜笉鍚岀‖浠讹級

| | Strata锛?脳V100 32 GB锛?| 鏈満锛?080 SUPER锛?|
|---|---|---|
| decode | 77.8 tok/s | 75.0 tok/s |
| prefill 4k | 2 498 tok/s | 1 090 tok/s |
| MTP 澧炵泭 | +15鈥?7 % | +37 % |

decode 宸蹭笌 V100 鎸佸钩锛?*prefill 鍙湁 V100 瀹炴祴鍊肩殑 0.44脳**锛?080S 鐨?fp16 绠楀姏绾︿负 V100 鐨?1.7脳锛夛紝prefill 鏁堢巼宸窛鏈€澶?鈫?P1锛圙EMM/璋冨害锛夋敹鐩婃槑纭€?
### 13.7 浼樺厛绾э紙P0 缁撹锛屾浛鎹?搂12.8 鐨勫垵鐗堟帓搴忥級

1. **P2 MTP 绮句慨**锛堝凡鏈?+37 %锛屼笖涓嶆敼鍙樻ā鍨嬭涔夛紱鎺ュ彈鐜?46 % 杩樻湁绌洪棿鈥斺€攕trata 鐨?rerank/鍚堝苟鍙弬鑰冿級銆?2. **P4 灞傚唴铻嶅悎**锛坄shortcut` 鍚堝苟銆佹敞鎰忓姏+MLP 鍗?kernel銆佸噺灏戞瘡灞?kernel 鏁帮紱鐩存帴鎵?搂13.4 鐨勭摱棰堬級銆?3. **P1 prefill**锛堝樊璺?2.3脳锛屼笖 prefill 鏄暱 prompt 棣栧瓧寤惰繜锛汫EMM tile/鎵硅皟搴?+ 閲忓寲鐩寸畻锛夈€?4. **P7 CPU 涓撳骞惰**锛坉ecode 鐨勫彟涓€绉嶆憡钖勶紝4080S 鐨?12 绾跨▼ + 3鈥? 涓苟鍙戣В鐮佸櫒鍙彔鍔狅紝闇€ GPU/CPU 涓よ矾瀹炴祴锛夈€?5. P3/P5/P8 鎸夊師璁″垝锛堟樉瀛樹笌闀夸笂涓嬫枃淇濈湡锛夈€?
## 14. P2 MTP 绮句慨锛?026-12-08锛?
### 14.1 draft 绐楀彛鎵弿锛? 096 token锛宍--greedy --lm-head-draft`锛?
| draft | decode | 鐢熸垚 | drafted | accepted | 鎺ュ彈鐜?| 鎺ュ彈浣嶇疆 |
|---|---|---|---|---|---|---|
| 1 | 98.1 / 101.5* | 320/301 | 183 | 118 | 64 % | [118] |
| 2 | 96.7 | 249 | 258 | 119 | 46 % | [91,28] |
| 3 | 96.4 | 331 | 483 | 171 | 35 % | [116,45,10] |
| 4 | 56.3 | 269 | 528 | 138 | 26 % | [95,29,11,3] |
| 6 | 琚?CLI 鎷掔粷锛坉raft_tokens 涓婇檺 5锛宍src/product/speculative_options.h:125`锛?| | | | | |

\* 涓ゆ draft=1 杩愯锛?01.5 涓哄悓鍙傛暟澶嶆祴锛夈€?
### 14.2 缁撹

- **draft=1 鏈€浼?*锛堢浉瀵瑰熀绾?75.0 tok/s +35 %锛夛紱draft鈮? 鏃?verify batch 鍙樺ぇ锛圡oE 姣?token 8 涓撳锛宐atch k+1 鈬?8脳(k+1) 娆′笓瀹?gather锛変笖鎺ュ彈鐜囦笅闄嶏紝鍑€鏀剁泭杞礋锛沝raft=4 宕╁埌 56.3銆?- 姣忔绾?16.2 ms 鈮?verify 13.3 ms + draft 鈮? ms + 鎺ュ彈妫€鏌?鈮? ms锛?*draft 鏈韩寰堜究瀹滐紝涓绘ā鍨?verify 涓诲**銆侾2 鐨勫墿浣欎綑閲忓彧鏈夋帴鍙楃巼锛?4 % 鈫?80 % 绾?+10 %锛夋垨璁╀富妯″瀷鍙樺揩锛圥4/P1锛夈€?- CUDA Graph 宸茬敓鏁堬細graph 101.5 vs `--no-cuda-graph` 98.0銆?- 鍐崇瓥锛氶粯璁?draft=1 淇濇寔涓嶅彉锛涜嚜閫傚簲 draft锛堟寜杩戞湡鎺ュ彈鐜囧垏鎹?0/1锛夊拰 tree verify锛坱op-2 鍊欓€夊叡浜?anchor锛夊垪鍏?P8 澶囬€夛紝涓嶅湪鏈疆杩姐€?*杞悜 P4**鈥斺€旀瘡 token ~400 涓?kernel 鐨勫眰閾炬墠鏄ぇ澶淬€?

## 15. P4 性能：融合内核第一刀与 KV 量化代价（2026-12-09）

### 15.1 方法：端到端 A/B，不做段级计时
段级 `cudaEvent` 计时在 CUDA Graph capture 期间非法（`cudaErrorInvalidResourceHandle`，且会拖垮进程），已放弃。
此后每次优化保留一份优化前二进制（如 `build-4080s/apps/ninfer_prefusion.exe`），用同一 prompt、同一环境串行跑 A/B，
并以 `--print-token-ids` 对比贪心 token 序列，确保"更快但等价"。

注意：所有基准必须**串行**执行；两个引擎并发同一 GPU 会让读到的数字直接失真（本期曾把 int8 45 tok/s 误测成 fp8 5.7 tok/s）。

### 15.2 第一刀：hyper-connection 的 silu 与 gated mix 融合
`silu_scaled`（原地 `mul_scalar(1/4); silu`）与 `hyper_mix_gated`（`(1/mix) Σ logit_i · silu_scaled(stream_i)`）各替代
两次内核启动，per-tap 内核数 5 → 2，per-layer 10 → 4（4080 SUPER，4096 token 上下文，32 token decode）：

| 二进制 | decode tok/s（clean A/B） | 历史同环境 3 次 |
|---|---|---|
| prefusion | 74.2 | 65.3 / 68.7 / 69.3 |
| fused | 76.2 | 72.2 / 75.3 / 75.4 |

- 贪心 token 序列完全一致（4093 prompt token，64 decode token）。
- 收益约 +3% ~ +9%，取中约 +5%；单层绝对收益约 0.3ms，符合 10 次启动/层的估算。

### 15.3 KV 量化的 decode 代价（P1 重新定位）
同一 4093 token prompt、32 token decode、串行基准：

| KV dtype | decode tok/s | KV payload |
|---|---|---|
| bf16 | 76.3 | 160.0 MiB |
| int8 | 45.3 | 82.5 MiB |
| fp8 | 45.3 | 80.6 MiB |

量化 KV 目前把 decode 拖慢 41%：gather/反量化路径（int8/fp8 每个 KV 行都要解包）没有为 decode 的
"每步 1 token × 2048 选择行"形状做优化。结论：**P1 的价值是容量（8192→32768 上下文）而非速度**；
要让量化 KV 成为默认，必须先有和 bf16 同量级的量化 attention 内核（P4 候选：融合 dequant+dot 的 decode 专用内核）。

### 15.4 下一刀
fused attention：把 `rmsnorm + q/k/v projection` 合为一次输入变换，`o_proj + residual` 合为一次输出变换；
再评估 GDN 的 projection/conv/delta 合并。每刀保持 A/B 等价性与端到端收益记录。

## 16. P4 解码速度：融合与 KV 量化后续（2026-12-09）

### 16.1 已落地

- `ops::hyper_mix_gated` 与 `ops::attn_hyper`（`include/ninfer/ops/attn_hyper.h`）接入 `attn_mix`，单层 hyper 从 6 次通用 elementwise 降为 2 次（`hyper_input` + `attn_hyper`），相同环境 3 次取最好：**69.3 → 75.4 tok/s（+8.8%）**，256-token greedy ids 与未融合版逐 token 一致；提交见 §15。

### 16.2 KV 量化在 4093-token 上下文下的真实代价

| KV dtype | decode (tok/s) | 相对 bf16 |
|---|---|---|
| bf16 | 77.9 | 1.00 |
| int8-group64 | 46.4 | 0.60 |
| fp8-e4m3-row256 | 46.2 | 0.59 |

结论：QSA 稀疏路径的量化 gather 走的是"一个 block 扫全部 selected 行"的简单 kernel；长上下文下该 kernel 的并行度不足，把 §11.5 的容量收益在速度上全部吃掉。P4 的主要工作因此是**改写量化稀疏 gather 的并行结构**，而非继续调 attention 融合。

### 16.3 量化稀疏 gather 的 block 内切分（实验，默认关闭）

- 新增 `sparse_attention_quant_split_kernel` + `sparse_attention_quant_merge_kernel`（`src/ops/kernel/sparse_attention_quant.cuh`），把每个 (token, head) 的 selected 行切成 64 行一块并行算 online softmax，再用 merge kernel 归并；`src/ops/launcher/sparse_attention.cu` 提供 `sparse_attention_quant_split_launch`。
- 实测：int8 **46.4 → 74.5 tok/s**，fp8 同量级，量化相对 bf16 的损失从 40% 降到 ~4%。
- **已知缺陷（未解决）**：同一输入重复运行时第 3 个生成 token 会漂移（`3162` / `682` / `3106` 三种结果都出现过；bf16 路径稳定）。`compute-sanitizer --tool racecheck` 报 0 个 hazard，`cudaStreamSynchronize` 插入到 split kernel 之前只能推迟漂移点（第 15 token），未能消除。当前怀疑点是 split 路径与 append/页表/workspace 复用的交互，而不是 kernel 内归约顺序。
- 因此该路径默认关闭，只能通过 `NINFER_SPLIT_KV=1` 启用（实验开关，非产品行为）；默认 int8/fp8 仍走确定性简单 kernel。下一步应把 bf16 的 `sparse_attention_chunk_kernel` 结构（tokens×kv_heads×chunks + merge，已被验证确定性）移植到量化存储，而不是继续修正当前 split 方案。

### 16.4 int8 的 chunk 结构（实验，默认关闭）

- 按 bf16 `sparse_attention_chunk_kernel` 的结构新增 `sparse_attention_chunk_int8_kernel`（`src/ops/kernel/sparse_attention_quant.cuh`）：grid `(tokens, kv_heads, chunks)`，每块服务一个 KV head 组，cell 从 append 后的 paged cache 解码，partials 与 merge 复用 bf16 的布局。
- 实测 **int8 46 → 79 tok/s**（与 bf16 的 78–80 同档），量化损失基本消失。
- 首版在第 3 个 decode 步非法访存崩溃（`--max-new 2` 正常、`--max-new 4` 必崩）。根因已定位并修复：scale 平面是 `__half` 数组，内核按 uint8 指针做字节偏移加法，导致 `__half` 读取落在奇地址（`compute-sanitizer` 报 cache 分配内的 misaligned access，随后 `recurrent.cu:66 cudaErrorUnknown` 是 sticky 后续错误）；改为先转 `__half*` 再按其元素偏移索引后，4 步 decode 可稳定完成、76–80 tok/s。修复提交见 `fix(ops): align the int8 chunked gather scale reads`。
- 该路径已**转正（默认启用）**：确定性根因见 §16.5，修复后 4093-token、`--max-new 8` 连续 5 次输出完全一致，且与 bf16 的 8 个 token 逐 token 相同（`561 3841 13477 37550 33075 888 279 15217`）；decode 73.6–77.7 tok/s（bf16 77.5），即 int8 KV 以 bf16 的速度运行、显存减半。`NINFER_INT8_CHUNK` 开关已移除。

### 16.5 确定性：bump workspace 与 partials 重叠（最终根因）

- 最终根因不是 kernel 归约顺序，而是 **decode workspace 是 bump arena**：chunk kernel 的 `part_m/part_l/part_acc` 在 `workspace.alloc` 后可能落在 `out` 的字节区间内，甚至与 `q`/`new_k`/`new_v` 重叠。地址探针实测 `out=0x1816020300`、`part_acc=0x1816024500`（out 区 64 KiB，part_acc 起点就在其中），因此 kernel 写 partials 时会覆盖输入，merge 再读 partials 时又读到别的 block 已写入的 out 数据——漂移比例取决于 block 调度，表现为"约 1/3 的运行换一个 token"。
- 修复（`src/ops/wrapper/sparse_attention.cpp`）：分配 partials 后检查其字节区间是否与 `q`/`new_k`/`new_v`/`selection`/`positions`/`out` 任一重叠，重叠就继续 `alloc` 推进游标直到不相交。修复后 int8 chunk 5/5 稳定并与 bf16 一致（见 §16.4）。
- 之前的 "in-chunk 行改读 cache" 修复仍然有效且必要（量化 gather 不再依赖调用方的瞬态缓冲），但它单独不足以消除漂移；两者叠加后量化 decode 才可重复。
- **fp8 仍未收敛**：simple 路径 3 次里 1 次漂移、decode ~44 tok/s。已在 Qwen4 启动时拒绝 fp8 KV（错误信息 `fp8 KV storage is experimental for Qwen4`），仅 `NINFER_EXPERIMENTAL_FP8_KV=1` 可绕过；下一步把 int8 chunk 结构推广到 fp8 后再考虑放开。
- 在任何量化 dtype 进入产品 decode 之前，必须先消除这条路径的非确定性；int8 已满足，fp8 尚未。

### 16.6 尚未落地的融合

- residual+norm 融合（hyper 输出直接跨层进下一层 RMSNorm）与 GDN/attention 子层融合都未实现；下一步优先做 GDN 段与 attention 段的输入/输出融合，继续用 A/B 二进制做端到端验收。
## 17. P1 prefill：bf16 稀疏 gather 的 token 切块（2026-12-09）

### 17.1 归因

`nsys profile --trace=cuda,nvtx` + `nsys stats --report cuda_gpu_kern_sum`（4071-token prompt、bf16、`--max-new 1 --no-cuda-graph`，prefill GPU 时间合计约 2.2 s）显示：

| kernel | 占比 | 实例 | 平均 |
|---|---|---|---|
| `sparse_attention_bf16_kernel` | **52.4%** | 20 | 57.9 ms |
| `indexer_scores_kernel` | 11.6% | 40 | 6.4 ms |
| `bf16_linear_generic_kernel` | 8.6% | 16 | 11.9 ms |
| `sparse_moe_prefill_q4_gate_up` | 4.6% | 160 | 0.66 ms |
| q8 rowsplit GEMM（三档合计） | ~12% | 750 | — |

稀疏 gather 之所以慢：它沿用 decode 的"每 (token, 每 KV head) 一个 block、块内串行扫 2048+ selected 行"结构，prefill 的 1024 个 query 只有 `tokens×kv_heads` 个 block，完全喂不满 GPU。

### 17.2 改动

`src/ops/wrapper/sparse_attention.cpp` 的 bf16 分支不再限制 `tokens <= 4`：按 `kTile = 32` 个 token 一片循环，对 `q/new_k/new_v/selection/positions/out` 做指针偏移构造 `Tensor` 视图，每片调用已有的 `sparse_attention_chunk_launch`（grid `(tokens, kv_heads, chunks)`，64 行一块 + merge）。partials 的分配沿用"与所有输入/输出不相交"的推进循环，峰值按 32 token 计（≈16 MiB），prefill 不会撑爆 decode workspace。

### 17.3 结果（4071-token，`--max-new 8 --greedy --no-cuda-graph`，3 次）

| 指标 | 改前 | 改后 |
|---|---|---|
| prefill | 1.08–1.11k tok/s | **1.46–1.50k tok/s（+33–38%）** |
| decode | 77.5 tok/s | 77.4–77.9 tok/s |
| generated ids | `561 3841 13477 37550 33075 888 279 15217` | 完全一致（3/3 确定） |

复测 profile：`sparse_attention_chunk_kernel` 从 1.16 s 降到 **0.149 s（12.2%）**。prefill 的新大头是 `indexer_scores_kernel`（20.4%，249 ms / 40 次，均值 6.2 ms）与 `bf16_linear_generic_kernel`（15.5%，其中一次 67 ms 的大 GEMM 是 lm_head/split 输出的单 token 投影），两者是 P1 下一刀。

### 17.4 下一刀

- `indexer_scores_kernel`：把 `relu(Σ_heads q·k)·scale` 改成 tensor-core GEMM + relu/sum 后处理（现在每个 (query, group) 逐 head 累加点积，40 次 × 6.2 ms 偏高）。
- `bf16_linear_generic_kernel` 的 67 ms 实例：定位后换成 q8 或 split 输出 GEMM；若它只在单 token 上调用，考虑与 lm_head 的 draft/正式投影合并。
- 再做 chunked prefill 与 decode 的交织（Strata 的已知短板即未做 chunked prefill 交织，我们同样没有）；收益需要先有稳定的 prefill 归因。
### 17.5 稀疏 scores 的分块（2026-12-09）

- 新增 `indexer_scores_tiled_kernel`（`src/ops/kernel/indexer.cuh`）：按 32 token × 32 group 分块，`q` 块（32×heads×128）与 `k` 块（32×128）先入 shared memory，再由 256 线程算 32×32 个 `relu(Σ_heads q·k)`，每线程 4 个输出、bf16x2 成对点积；`head_dim==128`、`heads≤5`（shared ≤48 KiB）且 `tokens/groups≥8` 时启用，其余走原标量 kernel。`src/ops/launcher/indexer.cu` 的分派与 `tests/ops/test_indexer.cpp`（`OK indexer`）保持通过。
- 实测（4071-token，`--max-new 8`，3 次）：prefill **1.46–1.50k → 1.57–1.63k tok/s**；ids 与 bf16 参考逐 token 一致（3/3）；decode 75.3–78.1 tok/s。profile 中 `indexer_scores_kernel` 从 249 ms 降到 ~20–35 ms（已不在前 7）。
- 当前 prefill 时间分布（约 0.98 s GPU）：`bf16_linear_generic_kernel` 19%（其中一次 **63.5 ms** 的大实例，疑似 lm_head / 首 token 大 GEMM）、`sparse_attention_chunk_kernel` 15%（149 ms）、MoE gate_up 11%（107 ms）、q8 rowsplit GEMM 合计 ~27%。
- 下一步：先确认那个 63.5 ms 的 `bf16_linear_generic` 实例（grid/形状），若是 lm_head 则换 q8 或 split 输出 GEMM；随后 MoE 的 gate_up/down（107+53 ms）与 q8 GEMM 的 tile 利用率。
### 17.6 通用 bf16 linear 的分块（2026-12-09）

- `src/ops/linear/bf16/shapes/generic.cu` 增加 `bf16_linear_tiled_kernel`：块级 64 输出行 × 64 token、K 步 32 的 shared-memory 分块 GEMM，每线程 4×4 输出；`tokens >= 16` 时启用，decode 宽度仍走原 gemv 路径（`OK BF16_A16 Linear`）。
- 动机：Qwen4 的 PLE/hyper 一次性投影（`8192←2048`、`2048→2048`、`8192→256`、`256→8192`，每个 prefill chunk 各一次）此前走"一线程一输出、x 按行重复读"的朴素 kernel，17 GFLOP 的形状只有 ~0.27 TFLOPS（单次 63.5 ms）。
- 实测（4071-token，`--max-new 8`，3 次）：prefill **1.57–1.63k → 1.69–1.75k tok/s**；ids 3/3 与 bf16 参考逐 token 一致；decode 77.0–78.1 tok/s。profile 中该 kernel 已跌出前 5。
- 当前 prefill 分布（约 0.85 s GPU）：sparse chunk 17.5%（149 ms）、MoE gate_up 13.1%（111 ms）、q8 rowsplit GEMM 合计 **33%**（110+96+72 ms）、MoE down ~5%。
- 下一步：q8 rowsplit 的 tile 利用率（33% 的最大项）与 MoE gate_up/down（合计 ~19%）；再评估 chunked prefill 与 decode 交织。
### 17.7 FP32 列拷贝：从 85k 次 memcpy 到 1 个 kernel（2026-12-09）

- `nsys` 的 `cuda_api_sum` 暴露了真正的 prefill 瓶颈：**85 224 次 `cudaMemcpyAsync`**（API 时间合计 1.48 s，占 prefill 墙钟的大半），来源是 `indexer_copy_columns` 的 FP32 分支为每一列单独发一次 D2D memcpy——Qwen4 的 FP32 indexer key cache 每个 full-attention 层、每个 chunk 都要尾块合并，10 层 × 4 chunk × 每 chunk 2048 列 × 2 次 ≈ 8.2 万次。
- 修复（`src/ops/kernel/indexer.cuh` / launcher / `src/ops/wrapper/indexer.cpp`）：新增 `indexer_copy_columns_f32_kernel`，一次 kernel 拷完 `channels × columns`，wrapper 的 FP32 分支改为单次调用；`OK indexer` 通过。
- 实测（4071-token，3 次）：prefill **1.69–1.75k → 2.27–2.28k tok/s**；ids 3/3 与 bf16 参考一致；decode 79.6–80.1 tok/s。`cudaMemcpyAsync` 调用数降到 1 184 次（13.9 ms）。
- 与 P0 基线相比：prefill **1.08k → 2.27k tok/s（+110%）**，已接近 1×V100 的 2 498 tok/s 量级。
- 剩余 gap：`cudaLaunchKernel` 7 355 次（750 ms API）与 `cudaEventSynchronize` 574 ms（单次最大 572 ms）。后者对应 MoE prefill 每层把 `route_job_count` 读回主机来构建 job 列表，属 host 往返；下一步要么把 job 构建放到 GPU（persistent/scan kernel），要么用 device-side 动态并行/图，减少每层同步。
### 17.8 prefill 的 1.1 s 一次性会话开销（2026-12-09）

按 prompt 长度扫描（`--max-context 8192 --max-new 1 --no-cuda-graph`）：

| prompt tokens | prefill 墙钟 | prefill 速率 |
|---|---|---|
| 301 | 1.09 s | 277 tok/s |
| 401 | 1.14 s | 351 tok/s |
| 1 001 | 1.24 s | 807 tok/s |
| 2 049 | 1.37 s | 1.50k tok/s |
| 4 071 | 1.81 s | 2.25k tok/s |

墙钟随 token 数的斜率约 **0.17 ms/token（≈5.8k tok/s 的纯 chunk 计算）**，截距是 **≈1.0 s 的一次性会话准备**。nsys 的 NVTX 分解（301-token 请求）证实：`ninfer:prefill` 1.25 s 中 `prefill.chunk`（真正的层计算）只有 **105 ms**，其余约 1.15 s 在一次 `ninfer:program.submit` 里，且伴随一个 **458 ms 的 `cudaEventSynchronize`**（`context_completion_`，materialization 路径）与 97 ms 的 `cudaStreamSynchronize`。

结论：P1 的 pure-chunk 吞吐已经达到 ~5.8k tok/s，短 prompt 的 2.27k 是被一次性会话开销拖下来的。进一步用 serve 验证：同一进程内第二个 8-token 请求只要 126 ms（第一个 207 ms），说明这 ~1.1 s 是**进程内首个请求的一次性预热**（workspace 分配、kernel 库加载后的首轮计划缓存等），不是每请求成本；CLI 单次运行因此把预热算进了 prefill。稳态每请求成本很小，后续优化重心仍是层内 kernel 数（P4）、MTP（P2）与 CPU 专家并行（P7），预热本身不再作为优化目标。
### 17.9 decode 的单步 kernel 预算（2026-12-09）

301-token prompt、`--max-new 25` 与 `--max-new 1` 两次 nsys 相减，得到纯 decode（24 步、1 前缀 token）的 kernel 时间：**12.36 ms/step**（与 80–81 tok/s 一致）。

| 类别 | ms/step | 次/step | 单次 |
|---|---|---|---|
| `q8_rowsplit_gemm_simt`（小 GEMM） | 3.04 | 260 | 11.7 µs |
| `rmsnorm_grouped` | 1.71 | 84 | 20.4 µs |
| GDN 的 `q8_k2048_decode`（conv epilogue） | 1.52 | 30 | 50 µs |
| MoE `sparse_moe_d3`（gate/up） | 1.09 | 40 | 27 µs |
| MoE `sparse_moe_d4`（down） | 0.73 | 37 | 20 µs |
| MoE `sparse_moe_d2`（router） | 0.37 | 40 | 9.4 µs |
| `q8_ksplit_mma`（共享专家/注意力） | 0.93 | 40 | 23 µs |
| `q6_rowsplit_gemm_simt`（lm_head，1 次） | 0.70 | 1 | 695 µs |
| `bf16_linear_generic`（PLE/hyper） | 0.43 | 4 | 107 µs |
| 其余 | ~1.8 | — | — |

`rmsnorm_grouped` 84 次 = 40 层 × 2 + PLE/最终；MoE 的 d2/d3/d4 都是 40 次/步（每层一次）。最大单项是 **260 次小 GEMM（≈每层 6.5 次）**：这是下一刀（把每层多个小投影合并成一次 GEMM）的主要目标；其次是 84 次 rmsnorm（可把 residual add + norm 融进相邻 kernel）。
### 17.10 rmsnorm 访存展开（2026-12-09）

`rmsnorm_grouped_kernel` 是每 warp 一个 group、按 `h += 32` 的**单元素依赖链**访存：解码时 84 次/步、平均 20.4 µs，1 token × 8 192 维却接近 36 µs（grid=1 的 warp 只有 2 个活跃），瓶颈是 HBM 延迟而不是带宽。改为一次展开 8 个跨步 bf16 读取（求和用 `fmaf`，第二遍写回展开 4 个）后：

| 指标 | 之前 | 之后 |
|---|---|---|
| decode（4071-token prompt，8 token） | 80.7 tok/s | **85.0 tok/s** |
| prefill | 2.27k tok/s | 2.23k tok/s（±噪声） |
| 生成 token ids | `561 3841 13477 37550 33075 888 279 15217` | 完全一致 |

`ninfer_rmsnorm_test` 输出 `OK rmsnorm`。展开只改变 FP32 求和的结合顺序，bf16 归一化输出在 1 ULP 内，采样结果不变。




## 18. P7 CPU 专家内核（2026-12-09）

P7 面向 16 GB 产品线：专家权重以 host 驻留（binder 已支持 `Residency::Host`），设备侧保留 LRU 热缓存，溢出部分由 CPU 就地计算。本节的结论来自 4080S 上的测量。

### 18.1 为什么必须 CPU 就地计算

`out/p7/pcie_probe.cu` 实测：H2D pinned **23.9 GB/s**、D2H **26.2 GB/s**、pageable H2D 11.7 GB/s。q4 制品每个 token 的专家权重约 1.12 GB（单专家 ≈3.5 MB × 8 × 40 层），纯 H2D 需 **47 ms/token**，而当前 decode 约 12 ms/token。因此"每 token 把专家搬上卡"不可行，只有"命中设备缓存的专家走 GPU、其余走 CPU"这一条双路。

### 18.2 CPU GEMV 基线（已实现）

`src/ops/sparse_moe/cpu/expert_gemv_cpu.{h,cpp}` 实现 q4_g64 / q6_g64 / q8_g32 的单 token GEMV，逐字节按 artifact 的 RowSplit 平面解码，FP32 累加；`tests/ops/test_expert_gemv_cpu.cpp` 用已知重打包装的精确 oracle 校验三档布局（`OK expert_gemv_cpu`）。

`out/p7/bench_cpu_gemv.cpp` 在 4096×2048 q4（单专家 gate_up 规模）上测得：

| 线程 | 时间 | GFLOP/s |
|---|---|---|
| 1 | 6.53 ms | 2.6 |
| 4 | 1.84 ms | 9.1 |
| 16 | 1.26 ms | 13.3 |

标量基线的瓶颈是逐权重依赖链与 nibble 解包，尚未做 AVX2/AVX-512 向量化；按 Qwen4 每 token 约 2.0 GFLOP 的专家计算量，标量 CPU 单路需要数十毫秒，只能承担小比例溢出。P7 后续工作：SIMD 解码（q4/q6/q8），再与设备 LRU 命中率一起做端到端调度。

## 19. P2 MTP 与 CUDA Graph 的现状（2026-12-09）

之前"初版 MTP 不接受 CUDA Graph 捕获"的判断已不成立：当前 `decode_mtp_batch` 有独立的 `mtp_graphs`/`mtp_wide_graphs` 图族，默认（不加 `--no-cuda-graph`）就能捕获。实测（q4e-q8 制品，`--spec mtp --draft-tokens 1`，短 prompt 128 token）：

- decode **84.7 → 136.7 tok/s**（+61%），acceptance 98.4%、1.98 tok/round，贪婪 ids 与主模型逐 token 相同。
- 4071-token prompt、32 token：**83.0 → 105.3 tok/s**（+27%），acceptance 57.9%。
- **但**该长上下文场景下第 12 个 token 起贪婪 ids 与主模型分叉（前 11 个相同），说明验证轮的接受/回写存在缺陷，暂不可作为默认路径。
- 另发现：`--max-context` 较小（如 1200）时 MTP 启动即失败——`preparing CUDA graphs` 阶段在 capture 中 `cudaMalloc`（`cudaErrorStreamCaptureUnsupported`），需要把 MTP 验证轮的工作区改为 plan 期预分配。

结论：P2 的收益已经量化（短上下文 +61%、长上下文 +27%），但正确性与小容量启动两个缺陷必须先修复，才允许关闭 P2。
## 13. MTP verify divergence: the dense route diverges too (2026-12-09)

The open defect recorded in the hand-off notes was "sparse context, MTP verify window wider than one
column: logits disagree with the target model". Reproduced on a 2,466-token prompt, three tokens
agree and the fourth diverges:

    no MTP      279 8906 172113  369 2708 314 32871 11
    sparse+MTP  279 8906 172113 13081 28417 639 24834 11
    dense +MTP  279 8906 172113 13081 28417 639 24834 11   <- identical to sparse+MTP

So the divergence is **not** in the attention path: `--qsa-dense` and the indexer route produce the
same wrong continuation, which rules out both the `valid_columns` gap in the sparse branch and the
`cache.groups`/tail arithmetic as the cause. What remains is the verify round itself.

`NINFER_DUMP_VERIFY=1` prints each verify column as `(position:argmax)`; the first round reads

    [verify] columns: (p2466:8906) (p2467:561) (p2468:172113) (p2469:8906)

while the reference says position 2467 must predict 172113. The value it does predict, 561, is the
MTP draft for that column - i.e. the target model behaves as if it had already seen the next draft
token. That is the shape of a causality violation, not a numerical one: a column is attending to a
cell that lies after it.

Further measurements narrow it to the verify round's per-column attention:

    no MTP, indexer route   279 8906 172113  369 2708 314 32871 11   (reference for that route)
    no MTP, dense route     279 8906 172113 13081 28417 639 24834 11
    MTP  + dense route      279 8906 172113 13081 28417 639 24834 11   == its own reference
    MTP  + indexer route    279 8906 172113 13081 28417 639 24834 11   == the *dense* reference

So MTP is lossless on the dense route and wrong on the indexer route: with MTP on, the indexer
route emits the dense continuation. `NINFER_DUMP_VERIFY` also shows the verify round really does
take the sparse branch (`[attn] verify layer=0 sparse=1 batch=1 width=4`) and that the rewind never
fails, so `sparse_allowed` is not the cause - the previous hand-off note guessed at that gate and
`NINFER_TRACE_INDEXER` never fires.

What the divergence actually is: in the first verify round the indexer route predicts the draft it
should have rejected. Position 2467 must predict 172113 and instead predicts 561, which is the
draft sitting at position 2468 - a column behaving as if it had read a cell *after* itself. The
dense route does the same thing with MTP on and is correct with it off, so the defect is in how a
multi-column verify round feeds and masks the target model, not in the indexer's pool arithmetic.

Already excluded as causes: the verify inputs and positions (`speculative_prepare_verify_inputs`
writes `positions[j] = base + j`, ids `[anchor, draft0, ...]`, and the dump confirms p2466..p2469),
the batch layout (`batch == 1`, so `[width, batch]` and `[batch][width]` coincide), the pool count
and tail (`groups=617 / pooled=2468`, and each column's selection was checked column by column), and
the sparse/dense branch selection. Root cause (found): the selection does not contain the cells near the column's own position.

The width-4 oracle case in `test_sparse_attention_wide.cpp` passes, so the chunked gather handles
several columns correctly; the fault is in what those columns are given. Dumping a verify column's
selection shows

    p2467 used=2048 head: 0 1 2 3 ...   tail: ... 604 605 606 607

- the top-512 pools cover cells 0..2047 and 604..607, and nothing in 2448..2467. The column's own
position is 2467, and `indexer_selection`'s tail only starts at `((pos+1)/ratio)*ratio = 2468`,
which is past the position, so the tail is empty. The pool that holds 2464..2467 is simply not among
the 512 picked, and nothing forces it to be.

One column at a time hides this: with width 1 the pool-forming cadence differs, the pool holding the
current position usually *is* picked, and the reply matches. A four-column verify round changes that
cadence, the pool falls out of the top 512, and the column can no longer see itself - which is why it
then predicts the next draft instead of the token it should produce.

Fixed (403b969 and the commit after it): `indexer_selection` now starts its tail at the column's own
pool (`position / ratio * ratio`) instead of the next pool boundary, and skips that pool when
expanding the top-k picks so its cells are not weighted twice. The selection grew by one cell
(`budget + ratio`). Dumping again shows every column covering itself:

    p2466 tail: ... 2464 2465 2466
    p2467 tail: ... 2464 2465 2466 2467
    p2468 tail: ... 2468
    p2469 tail: ... 2468 2469

That was a real defect and it is gone, but it is **not** the MTP divergence: after the fix the
indexer route still emits the dense continuation. The remaining evidence points at column mapping
rather than selection: in the first verify round two columns predict exactly their own input token
(`p2467:561` when 561 is that column's input, `p2468:172113` likewise), which is the shape of a
hidden/logits column mismatch, not of a column that cannot see itself.

Second real defect, and this one was in the verify inputs: `speculative_prepare_verify_inputs`
clamped the position of the columns past `extent` onto the last valid one
(`base + (j <= extent ? j : extent)`), so two columns shared a cache cell and the later append
overwrote the earlier column's K/V:

    [verify] valid=3  inputs: 279 18259 13 279
    [verify] columns: (p2466:8906) (p2467:599) (p2468:733) (p2468:19367)   <- two p2468

Every column now gets its own position (`base + j`); the unused ones are dropped through
`valid_columns` anyway, and giving them their own cell stops them from corrupting the kept ones.
After the fix the same round reports `valid=4` with distinct positions.

What is left is not a defect in the gather, the selection or the positions. It is the pool cadence:
a four-column round pools four tokens at once, a one-column decode pools them one at a time, and the
two produce different pool boundaries - so the indexer route picks different cells and predicts a
different token. That is why the draft sequence proposed by the (dense-trained) MTP head gets
accepted on the indexer route: the route's own prediction differs from its one-column behaviour, not
from the reference.

Root cause (found, and it was not the cadence): `indexer_prefill` returned an **all -1 selection**
whenever the step completed no pool.

    if (pools == 0) {
        ...
        cudaMemsetAsync(selection.data, 0xFF, selection.bytes(), stream);   // every cell -1
        return;
    }

A decode step appends one token, so three of every four steps complete no pool (`group_size` is
four) and those three attended to **nothing** - the sparse branch ran, found no cell, and wrote
zeros. A verify round that appends four columns at once always completes a pool, so it never showed
the defect: that is the entire reason multi-column rounds "looked like the dense route" and the
one-column route did not.

Dumping the indexer confirmed it: with `--max-new 8` the indexer only printed at `p2467` and
`p2471`, exactly `group_size` apart - the steps that completed a pool. The other steps returned
early.

Fixed by making only the **pooling** conditional (`if (pools > 0)`) while the scores, top-k and
selection still run every step, so a step that completes no pool selects from the pools that already
exist plus its own tail, as the reference does.

After the fix the indexer route and the dense route agree, MTP is lossless on both, and it is also
faster: on the 2,466-token prompt, 48 generated tokens, `draft_tokens=3` went from 76.1 to 129.3
tok/s (1.70x) with 29 accepted tokens (16/9/4 by position) - the acceptance rate rose from about 40%
to about 60% because the drafts are no longer accepted on a corrupted continuation.

Tool: `NINFER_DUMP_VERIFY=1 ninfer ... --print-token-ids` prints four verify rounds (columns with
their positions and argmax) and, for rounds of at most eight columns, the indexer's pool count,
carried tail and each column's first/last selected cells.


## 14. Making the indexer route capture-eligible

The indexer route could not be captured, which is why it lost to `--qsa-dense` at every context
length even after the indexer itself was made four times cheaper. A graph freezes kernel arguments
and launch shapes at capture time, and this route changed both on every token.

Strata's design for the same problem is a single device buffer of per-token values, written with one
pinned H2D copy per step:

    enum QsaStep : int { kStepPos, kStepNKv, kStepNBid, kStepWidth, kStepCount };
    /// This exists so the QSA layer can be a CUDA graph... any per-token argument is frozen at its
    /// first-token value on replay - silently, because the graph still runs and still produces
    /// finite output.

Three changes bring this route to the same shape:

1. **The pool cache is sized from the plan, not on demand.** `indexer_prefill` used to grow the
   compressed-key cache with a `cudaMalloc` when a request needed more pools than the last one -
   inside a decode step, so never capturable, and it made the topology depend on which request
   arrived first. It is now sized to `capacity / group_size + 2` and a step that would overflow
   throws.
2. **The live pool count reaches the kernels through memory** (`IndexerStep` in the sequence, one
   pinned H2D copy per step). `indexer_scores` and `indexer_topk_masked` take a `groups_step` device
   pointer and mask with it, so the argument list no longer carries a per-token scalar.
3. **Shapes come from the capacity.** The score tensor and the score grid span `capacity_groups`
   instead of the live count, so a step that appends one token launches the same topology as any
   other. A tile beyond the live pools returns early.

Opt in with `NINFER_QWEN4_INDEXER_GRAPH=1`. Capture succeeds, the twelve-token continuation is
identical to the eager route, and in one same-window pair the sparse route went from 80.2 to 99.7
tok/s - above `--qsa-dense`'s 97.5 measured earlier, which is the first time the indexer route has
not been the slower one.

The last two blockers are cleared and the route is the **default** (`NINFER_QWEN4_INDEXER_GRAPH=0`
opts out for comparison):

* **The split-K partials now come from a Program-owned buffer.** They used to be carved out of the
  bump arena, which also holds the attention roots, so they could land inside `q`, `new_k`, `out`
  and friends; a retry loop dodged that and made the addresses depend on how many retries it took,
  which a captured graph cannot survive. Strata keeps the same data in a plan-time
  `attn_scratch` pointer rather than the arena, and this now matches it. `sparse_attention` takes an
  optional caller-owned `SparseAttentionScratch` and falls back to the arena only when none is given.
* **The per-step upload has a per-sequence pinned mirror.** It was a process-wide static, so two
  lanes that wrote it and then each copied it would upload whichever write landed last.

Same-window pairing at 2,466 tokens, 16 tokens generated: eager 80.2, captured 97.7.

### An independent problem the concurrency run exposed

Driving three concurrent requests through the server and comparing against the same three run
serially: the first lane matches, the second and third differ (punctuation for one, wording for the
other), and serial replay of the same request is stable. **The dense route does exactly the same**,
so this is not the indexer route and not this work - it is a pre-existing batch-path
non-determinism. It needs its own investigation; it is recorded here so it is not mistaken for a
regression from this route.


## 15. Prefill: the sparse route is 1.31x behind, and why

Measured on the 6k prompt, four tokens generated, same window:

    sparse  prefill  3.89k / 3.98k tok/s
    dense   prefill  5.14k / 5.22k tok/s

The "9.4x behind" figure quoted earlier in this note is **stale**: it predates the indexer fixes
(parallel selection, tiled scores) and must not be used.

`NINFER_PROFILE_SPARSE` on the same run puts the split at **indexer 0.632 ms/layer against attention
4.674 ms/layer** - 88% of the layer is attention, so prefill is not indexer-bound.

The cause is dispatch. Every chunked path in `sparse_attention` is gated on `tokens <= 4`, and a
prefill chunk arrives with hundreds of tokens, so it falls through to `sparse_attention_launch`, the
generic per-query kernel: FP32 dot products with a warp reduction per head and cell. For a 418-token
chunk that is 418 x 2052 cells x 2 KV heads x 256 dim, about 439 MMAC per layer, on CUDA cores. Dense
prompt attention runs the same arithmetic on tensor cores, which is where the 1.31x comes from.

The gate cannot simply be relaxed: the chunked path sizes its split-K scratch as
`tokens x kv_heads x chunks x 16` accumulators of 256 floats, which at 418 tokens is ~450 MB.

### What Strata does, and what to copy

`qsa_prompt_attn.hpp` describes exactly this situation and its replacement:

> `qsa_decode_attn_batch` serves a prompt one query at a time with the decode kernel ... 64-cell chunks
> whose partial sums go through global scratch to a second (merge) kernel. At 32K that is 21% of the
> prompt. ... This kernel keeps the same per-query selection (no masking, no union) and reads the same
> pools, but: one block per (query, KV head) walks all its selected cells in chunks of 32 with an
> **online softmax: no split-K scratch and no merge kernel**; q.k and p.v are m16n8k16 FP16 MMAs with
> FP32 accumulation.

That is the design to port: one block per (query, KV head), online softmax over 32-cell chunks,
tensor-core MMAs with FP32 accumulation, no scratch and no merge. It removes both the scratch blow-up
that blocks prefill from the fast path and the CUDA-core bottleneck.

### Measured exclusion: the split-K partials are not the bottleneck either

The chunked path is already what prefill uses - that branch has no `tokens <= 4` gate, it tiles 32
tokens per launch - so the traffic hypothesis had to be tested rather than assumed. The partials are
sized `tokens x chunks x kChunkMaxGroup x 256 x 4 x 2` bytes, about 450 MB per layer at 418 tokens
with `kChunkMaxGroup = 16`, while the widest group Qwen4 can produce is `heads / kv_heads = 8`.
Halving the constant therefore halves that traffic, and it changed prefill speed by nothing:

    kChunkMaxGroup = 16    3.89k / 3.98k tok/s
    kChunkMaxGroup = 8     3.79k / 3.95k tok/s

So the kernel is not memory-bound on its partials; it is **instruction-issue bound on CUDA cores**,
which is exactly what Strata's header says about their own pre-replacement kernel ("limited by
instruction issue, not memory (~150 GB/s of logical reads, 3.4 TFLOP/s)"). The change was reverted
because it bought nothing.

A second structural knob was tested the same way and also bought nothing: raising `kChunkCells` from
64 to 256 cuts the cell chunks per query from 33 to 9, which shrinks both the merge work and the number
of split-K partials by 3.6x (and costs ~6 KB of shared memory, because K is read straight from global
and never staged). Prefill measured 3.93k / 3.87k tok/s against a 3.89k / 3.98k baseline, i.e. inside
the noise. That change was reverted too.

So neither the partials' size nor the number of chunks matters, which is what "instruction-issue bound
on CUDA cores" predicts: the same number of multiply-accumulates is issued either way, on the same 32
lanes. That leaves the tensor-core prompt kernel as the only lever.

### The ceiling, stated plainly

Dense prompt attention runs the same arithmetic on tensor cores and measures 5.14k-5.22k tok/s, so a
perfect sparse prompt kernel can recover **at most 1.31x on prefill** - and prefill is only part of
time-to-first-token. That is the number to weigh against the cost of a new MMA kernel.

Precision note worth copying too: Strata splits q and p into FP16 hi + lo parts (two MMAs each) so the
result differs from the FP32 kernel only by summation order, which keeps the prompt quality gate
comparable. A plain FP16 cast would not.


## 16. Single-pass prompt attention, step one (opt-in)

`NINFER_PROMPT_ATTN=1` selects `sparse_attention_prompt_kernel`: one block per (query, KV head) that
walks the whole selection - no split-K scratch, no merge kernel - which is the structure Strata
replaced their decode-shaped prompt kernel with (`qsa_prompt_attn.hpp`).

Step one keeps the same CUDA-core arithmetic on purpose, so the result is comparable token for token
with the path it replaces, and it is:

    prompt kernel   561 1727 4202 303 279 1433
    chunked path    561 1727 4202 303 279 1433

Prefill measures at **parity** - 3.66k / 3.71k against 3.48k / 3.74k tok/s - which is what the earlier
measurements predict: removing the scratch and the merge cannot help a kernel that is bound by
instruction issue on CUDA cores. The gain has to come from step two, the m16n8k16 FP16 MMAs with FP32
accumulation that Strata describes, with q and p split into hi + lo parts so the result differs from
the FP32 path only by summation order.

Because it is at parity and not yet faster, the kernel is **opt-in**: the default path stays the one
that has been exercised most. It is a tested foundation for step two, not a speed-up on its own.


## 17. Tensor-core prompt attention: parity, not a win

`NINFER_PROMPT_ATTN_MMA=1` (with `NINFER_PROMPT_ATTN=1`) runs the score phase on the tensor cores:
`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` with FP32 accumulation, q split into an FP16 hi +
lo pair (pre-scaled by a power of two so its largest value sits near 2^14, exactly, which also keeps the
lo halves out of FP16's subnormal range) so the product keeps ~22 bits. K arrives as BF16 and every
BF16 value is exactly representable in FP16, so the conversion on load is lossless.

It is correct: tokens are identical to the CUDA-core path

    mma         561 1727 4202 303 279 1433
    cuda cores  561 1727 4202 303 279 1433

and it is at parity in speed - 3.67k against 3.54k tok/s on the first pair.

That is where this stops. Prefill is not the problem it looked like: 3.9k tok/s against dense's 5.2k,
a 1.31x gap, reached only through the sparse route that the model's own semantics require. Four
independent levers were measured and none of them moved it (indexer share, split-K partials, cell-chunk
size, tensor cores for the score phase), which is consistent with a route whose remaining cost is the
KV gather itself.

Both prompt kernels stay behind `NINFER_PROMPT_ATTN`, off by default. They are correct and tested, so
they remain available, but nothing in the default path changed.

## 18. Quantized KV prefill: the tiled kernel now reads the codes (2026-12-12)

Prefill with fp8 or int8 KV measured 118-122 ms per layer against bf16's 6.2 ms, i.e. 19x slower, and
that is what a long prompt hit: at a 20.4k-token prompt the run reached ~590 tok/s where bf16 reached
3.5k, with the first chunks fast only because the pool was still short.

The route was the problem, not the arithmetic. The tiled chunked kernel required
`KvCacheStorage::BFloat16`, so quantized KV fell through to `sparse_attention_quant_kernel`, which walks
every selection row inside one block with a 256-thread reduction and eight barriers per row - a latency
chain over ~2051 rows, and splitting the rows does not help because the per-row dependency stays (measured:
splitting changed 122 -> 118 ms).

The chunk kernel now takes a `ChunkKvMode` (bf16, fp8, int8): the cache pointers become `void*` plus the
two scale planes, each lane's eight key dimensions come from eight code bytes times the row (fp8) or
64-wide group (int8) scale, and the value step multiplies its code by the same scale. A quantized cache
already holds the chunk the op appended, so the `new_k`/`new_v` bypass is disabled for those modes and the
scale-plane offset is staged per cell beside the row offset. The launch is tiled over 32-token steps like
the bf16 path, which bounds the partials workspace.

Measured on this artifact (RTX 4080 SUPER, one CLI thread, `--prefill-chunk 1024 --greedy --no-cuda-graph`):

| KV | prompt tokens | prefill | attention ms/layer |
|---|---|---|---|
| fp8 (before) | 10 223 | 595 tok/s | 122.3 |
| fp8 (after) | 10 223 | 2880 tok/s | 6.8 |
| int8 (after) | 10 223 | 3080 tok/s | - |
| bf16 (unchanged) | 10 223 | 3040 tok/s | 6.2 |
| fp8 (after) | 20 423 | 3460-3540 tok/s | - |
| bf16 | 20 423 | 3500 tok/s | - |

Quality: at 20.4k tokens fp8 and bf16 produce byte-identical greedy continuations, and the tiled route
matches the old dense route byte for byte at 10k. The op-level A/B test drives both routes by
calling their launchers directly, so no runtime switch is involved (§23).

### 18.1 The rotated int4 storages join the same path (2026-12-12)

rk8v4, rk4v4, rk4v4-e8 and rk2v4-e8 rotate K and V through an in-group H64, so the tiled kernel needs
the transform, not just a dequant. The pieces that made it cheap:

- the H64 is six butterflies inside each 64-wide group, and one warp lane already owns eight consecutive
  dimensions: strides 1, 2 and 4 stay inside the lane's registers and 8, 16 and 32 pair the eight lanes
  that share the group, which is a width-8 shuffle. So the key row is decoded, rotated and dotted with a
  natural query without any shared-memory row;
- the four storages differ only in the key plane: rk8v4 one signed byte per dimension, rk4v4 and
  rk4v4-e8 two signed nibbles per byte, rk2v4-e8 one (root, log-radius/axis) pair per eight dimensions
  through the E8 table. V is packed int4 in all four, one scale per 64-wide group, so its decode is
  shared;
- values accumulate in the H64 domain exactly as the dense kernel does, and the per-chunk partial takes
  the same in-group transform once before it is stored. The merge is linear, so rotating the partial
  equals rotating the total.

Measured on this artifact (same method as §18: 10 223-token prompt, 16384 context unless noted):

| KV | prefill before | prefill after | text vs dense route |
|---|---|---|---|
| rk8v4 | 358 tok/s | 2900 tok/s | identical |
| rk4v4 | 355 tok/s | 2890 tok/s | identical |
| rk4v4-e8 | 354 tok/s | 2810 tok/s | identical |
| rk2v4-e8 | 313 tok/s | 2840 tok/s | identical |
| rk8v4 @20 423 | - | 3260 tok/s | - |
| rk2v4-e8 @20 423 | - | 3250 tok/s | - |

`rk8v4` and `rk2v4-e8` produce byte-identical continuations at 20.4k tokens as well. `sparse_attention`
and the op suite stay green.
## 19. Decode stage budget: bandwidth where it should be, latency in the selection (2026-12-12)

Decoder speed is 74-77 tok/s single request on this artifact (13.1-13.5 ms/step) at a 10k-token
context, bf16 KV, `--greedy --no-cuda-graph --max-new 32`. The per-kernel table in §17.9 is from
2026-12-09 and no longer describes the build, so the stages were measured directly with a temporary
per-stage CUDA-event instrument: one event per stage boundary, resolved once per step, so the
instrument cost one synchronisation per step instead of one per stage. That instrument has since
been removed - it was reached through an environment variable, and runtime configuration comes only
from startup flags (§23). The table below stands as the record of that measurement.
```
build-4080s\apps\ninfer.exe out\qwen4_35b_a3b_q4e_q8.ninfer --messages out\mid_msgs.json \
  --max-context 16384 --kv-capacity auto --kv-dtype bf16 --prefill-chunk 1024 \
  --max-new 32 --greedy --no-cuda-graph
```

| stage | ms/step | share | calls | bytes/step (est.) | effective |
|---|---|---|---|---|---|
| hyper (4-stream in_down/in_up/inject) | 4.20 | 31.6% | 80 | ~2.1 GB | 510 GB/s |
| gdn (a/b/output projection, conv, recurrence) | 2.52 | 19.2% | 30 | ~0.9 GB | 357 GB/s |
| mlp (MoE: 8 experts) | 2.48 | 18.9% | 40 | ~1.1 GB | 443 GB/s |
| indexer (score + top-k of the QSA pools) | 1.78 | 13.5% | 10 | ~10 MB | **5.6 GB/s** |
| dense sparse attention (the gather) | 1.04 | 7.9% | 10 | ~40 MB | **38 GB/s** |
| head (collapse + lm_head) | 0.81 | 6.2% | 1 | ~0.32 GB | 395 GB/s |
| hyper_apply | 0.31 | 2.4% | 80 | - | - |

Two conclusions follow.

The projections are within reach of the memory system: 357-510 GB/s against the 4080 SUPER's
~700 GB/s, and every one of them must read those bytes per token. Whatever is left there is GEMV
efficiency of 1.3-2x at best, not a structural mistake.

The selection and the gather are not. They move 50 MB in 2.82 ms, i.e. 1-5% of bandwidth, because
both are latency-bound and the decode round gives them almost nothing to work with: the pool top-k
launches one block per column and a decode round has one column, so a single block scans the whole
pool (2051 selected rows / ~4100 pools at a 10k context, 16x more at 262k) with eight radix passes
and a barrier per pass; the gather is one block per (column, kv head, 64-cell chunk), 66 blocks in
total on 76 SMs, each running a serial chain over its cells.

That is 21% of the step, and it is the part that grows with the context: it is the same selection
structure the prefill work in §18 just bypassed by slicing, and the decode side needs the parallel
form. Strata's `qsa_select.cu` is the reference here - scores per pool block in parallel warps, a
top-k over the block scores, then a refinement inside the selected blocks - rather than one block
over the whole pool.

Nothing in this section changed the default path; the instrument is opt-in.

### 19.1 The rotated int4 storages were the decode problem (2026-12-12)

The stage table hid a much larger defect than the latency split suggested. Measuring decode per
KV dtype showed rk4v4-e8, rk8v4 and rk2v4-e8 at **17.4 tok/s** against bf16's 77.6 - a factor of
4.3 - because the §18 tiled kernel was gated on `tokens >= 8` and only covered prefill. A decode
round therefore still ran the dense `sparse_attention_rot64_kernel`, which walks the whole 2051-row
selection inside one block per (column, head) with a 256-thread reduction and eight barriers per row.
It only looked acceptable at the short prompts the earlier checks used: a 38-token context selects
ten pools, so the serial walk is short, and it degrades linearly with context - which is the regime
a real request is in.

The tiled kernel takes any column count, and the gate now admits a single column - the plain decode
shape - while a wider verify window (2-7 columns) stays on the dense route:

| KV | decode before | decode after | text vs dense route |
|---|---|---|---|
| rk4v4-e8 | 17.4 tok/s | **76.7 tok/s** | identical |
| rk8v4 | 17.4 | 76.5 | identical |
| rk2v4-e8 | 17.4 | 77.4 | identical |

Measured at a 10 223-token prompt, 32768 context, `--max-new 16 --greedy --no-cuda-graph`. All
storages now land within 1.5% of each other (bf16 77.2, fp8 77.7, int8 76.7), so the KV dtype no
longer changes decode speed. Prefill is unaffected (2.90k tok/s at 10k, 3.30k at 20k) and through the
serving path with `--spec mtp --draft-tokens 3 --lm-head-draft --ngram chain` the same 10k request
reports 3894 tok/s prompt and 144 tok/s decode, against 142 before the change.

The wider verify window is deliberately left on the dense route. Admitting it there measured
86.8 tok/s against the dense route's 34.2 in the CLI with identical output, but through the serving
path - CUDA graphs, MTP - the same build reported 73 tok/s decode against 143 with the window on the
dense route, and no drafts were accepted. The two measurements disagree on the same kernel, so that
case gets its own investigation rather than a gate widened on CLI evidence; a first attempt that
gated on `tokens <= 1` also silently dropped prefill back to the dense path (3894 -> 370 tok/s
prompt), which is why the gate is now `tokens == 1 || tokens >= 8`.

One optimization was tried and rejected, recorded so it is not repeated. The decode pool top-k
looked like the biggest latency item because a single column means one block scanning the whole
pool. Splitting the pool into 8 ranges (one block each) and ranking the union produced *identical
selection* but ran 12x slower: an exact rank merge over `splits x k` candidates is O((splits*k)^2),
4096 candidates at k=512, which costs more than the scan it removes. Widening the single block to
1024 threads instead is free and worth 1.6% (indexer 1.83 -> 1.71 ms/step), so that stayed.

With the dtype fix in, the budget is again the one in §19 minus that defect: the projections hold
74% of the step at 357-510 GB/s of the card's ~700 GB/s, so what remains is GEMV efficiency worth
perhaps 25-35% in total rather than a structural 2x, and no single stage owns it.
### 19.2 The verify window: 2.5x in the CLI, nothing accepted through serving (2026-12-12)

> Superseded by §22: the route was not writing its output at all. The measurements below are correct;
> the attribution to the verify window itself is not.

Admitting the 2-7 column verify window (MTP drafts) to the tiled path was measured four ways, 10 223
token prompt, rk4v4-e8, `--spec mtp --draft-tokens 3 --lm-head-draft`:

| CUDA graphs | verify route | decode | drafts accepted |
|---|---|---|---|
| off | dense | 35.5 tok/s | 25 |
| off | tiled | **87.0** | 34 |
| on | dense | 141.8 / 143.4 | 48 |
| on | tiled | 143.6 / 143.6 | 48 |

With graphs off the tiled route is 2.5x faster and the generated text is byte-identical to the dense
route; with graphs on the two are equal and accept the same drafts. So the window itself is correct
and worth the change in the eager path.

Through the serving path it is not. The same build - one-column gate replaced by an all-columns gate,
nothing else changed - reproducibly accepts **no drafts at all**: 279 drafted, 0 accepted, 71 tok/s
decode, while the one-column gate on the same request gives 41/159 and 125 tok/s. Prompt processing
is unaffected in both (3897-4015 tok/s). The failure needs three things together (262 144 context,
`--ngram chain`'s wide window, CUDA graphs); with graphs off in the CLI it does not happen.

That read was wrong, and the instrument that settled it is worth recording. Two things were confused.
First, the serving path's verify calls are sixteen columns wide (`--ngram chain`), not four, so the
`tokens < 8` filter used to look for them matched nothing and "no output" was read as "not routed
there". Second, hashing the attention output of the same steps - 256 floats, FNV-1a, printed per call
- shows the tiled and dense routes producing **bit-identical** verify output on the serving path
(`aef0bff7d12c6484`, `cceeb01523903195`, `309b0157ec2cb555`, ... the same six hashes on both routes).
The route changes cost, not values.

The serving acceptance rate also varies run to run, 48/64, 34/96, 41/159, 31/94, 4/27 and 0/279
across runs of the same build, weights, prompt and flags - and that is the sampling defaults, not a
defect in the route. `default_sampling()` in the frontend sets temperature 1.0 / top_k 20 / top_p
0.95 for thinking and 0.7 / 20 / 0.80 for non-thinking, with presence_penalty 1.5 on the MoE
architecture, and a request that omits temperature gets them. With temperature above zero the
acceptance op is `speculative_accept_sparse_drafts`, a probabilistic rejection test against the draft
distribution, and the drafts themselves are sampled: every run picks different tokens, so its
acceptance count is an observation rather than a property. The CLI runs that looked stable used
`--greedy`, where `speculative_accept_greedy_drafts` compares argmax drafts under argmax targets and
reproduces exactly (48/64 twice, 32/87 three times). Any cross-engine or regression comparison has to
pin temperature to zero first; the 0/279 sample that started this investigation was one draw from the
sampling distribution.

The window therefore uses the tiled route like every other column count. The next step is the capture path rather
than the kernel: compare the arena layout a capture bakes against the eager one, since this branch
allocates its split-K partials per call (`part_acc` is `tiles x kv_heads x chunks x 16` floats, 16 MB
at the wide window) and the retry loop that avoids overlapping them only inspects q, selection,
positions and out. An overlap that is harmless when the arena is rewound per layer would be a live
aliasing bug inside a captured step.
## 20. The last question: is 220 tok/s reachable here (2026-12-12)

The 220 figure is not a decode rate. It comes from a strata community report
(`bench-results/2026-10-03-community-r9700-windows`) whose table columns are prompt tok/s, decode
tok/s, TTFT seconds and total seconds; the `219.84` on the 248k row is TTFT in seconds, and that
report's decode is **87.5 tok/s at 248k and 99.8 at 4k**, on a Radeon R9700 (gfx1201), with the
original Flash-Next model and IQ2_XS weights. Its own text asks for the medians to be read with a
10-15% band. So the comparison was never like for like: different GPU, different model, and about
half the bits per weight.

What the arithmetic says about this artifact. A decode step must read the weights it touches; from
the stage table in §19 the sum is about 4.4 GB per step (hyper 2.1, gdn 0.9, MoE 1.1, lm_head 0.32,
selection and gather negligible in bytes).

| step time | decode | effective bandwidth needed |
| --- | --- | --- |
| 13.1 ms (measured) | 76.3 tok/s | 336 GB/s |
| 6.3 ms | 158.7 tok/s | 698 GB/s - the card's peak, so this is the ceiling |
| 4.5 ms | 222.2 tok/s | 978 GB/s - above the card |

220 tok/s therefore needs more bandwidth than the 4080 SUPER has, whatever the kernels do. It is
reachable only by reading fewer bytes: at IQ2_XS's ~2.4 bits per weight the same step would move
~2.2 GB and 220 tok/s would need 490 GB/s, which the card can do.

Where that leaves the engine: the measured 336 GB/s against a 698 GB/s practical ceiling means the
remaining work is GEMV efficiency spread over several kernels (357-510 GB/s each in §19), worth
perhaps a quarter to a third and no single large item. The larger lever is the artifact - the dense
half is q8_g32_fp16 while the experts are q4_g64_fp16, and the hyper-connection block alone reads
2.1 GB per step, more than an IQ2-class artifact would read in total. A faster decode here is a
converter decision (Q4 or lower for the dense tensors), not another kernel.
## 21. The tiled verify window silently killed MTP (2026-12-12)

> Superseded by §22: the launcher never started the merge kernel, so the window computed nothing.
> Drafts died because the output tensor was never written, not because of the window.

`3e1ecac6` admitted the 2-7 column verify window to the tiled kernel because a CLI run measured
87.0 tok/s against the dense route's 35.5 with CUDA graphs off. On the serving path it broke the
speculative loop without changing the visible answer, which is why two earlier checks missed it.

The measurement that shows it, same 3 423-token cold prompt, same build, one flag apart:

| verify route | drafts | accepted | decode | prefill |
|---|---|---|---|---|
| tiled window | 87 | **0** | 56.2 tok/s | 778 ms |
| dense window (the A/B switch since removed, §23) | 40 | **17** | 37.5 tok/s | 5 078 ms |

Both routes produce the same final text, so "identical continuation" and "hashes of the attention
output match" were both the wrong checks: drafts are decided by logits at positions the greedy
argmax never exposes. The earlier hash comparison was inconclusive for a second reason too - its
`tokens != 1024` filter matched the partial prefill chunk (a chunk shorter than the cap), not the
verify calls, so it compared the wrong launches.

`8efe84ad` reverts the gate to `tokens == 1 || tokens >= 8`; the same request then accepts 15 of 46
again. The eager-path gain is given up until the mismatch is understood, which is the right trade for
a working speculative decoder.

What to test next, in order:

1. An op-level A/B for the rotated storages at 1, 2, 4, 6 and 16 columns, comparing the tiled kernel
   against the dense one on one quantized cache. No such test exists - both `test_sparse_attention`
   and `test_sparse_attention_wide` fix `KvCacheStorage::BFloat16` and four columns, which is exactly
   how this reached serving. `tests/ops/softmax_attention/causal_cache.cpp` already has the
   per-storage layout table to build the cache from.
2. The prime suspect is the in-chunk rows. The dense kernel reads them from `new_k`/`new_v` (bf16) and
   applies the H64 rotation per row; the tiled quantized kernel was written to ignore that bypass and
   read the paged cache for every row, on the assumption that the op appends the chunk before
   attending. If that ordering holds for prefill but not for a verify round, the tiled route sees the
   wrong rows for the columns it is verifying - enough to lose every draft while leaving the argmax
   intact. A warm request (prefix reused, `cache_n > 0`) accepts normally, which fits.
## 22. The tiled quantized route never wrote its output (2026-12-13)

Resolves §19.2 and §21. The gate now admits every column count.

The tiled kernel grew a quantized load this session, and its launcher - `sparse_attention_chunk_quant_launch` - started the chunk kernel and then returned. The chunk kernel only writes the split-K partials; the merge kernel that turns them into the caller's output tensor was never launched. Everything that ran through that route therefore read whatever the output buffer happened to hold.

That single omission explains the two symptoms that this session spent hours attributing elsewhere:

* a two-column verify window through the tiled route accepted **none** of 87 drafts on the serving path, while the dense route accepted 17 of 40 with the *same* final text - the drafts were reading garbage logits, and greedy text can survive a lot of garbage;
* the reported fp8 KV degeneration to a repeated character, which an unvalidated route change could hide.

The fix is one `finish()` lambda that launches `sparse_attention_merge_kernel` on every dispatch path, the rotated one included (it returns early).

The op-level A/B test that now guards this (`tests/ops/test_sparse_attention_quant_ab_test`) compares both routes on one quantized cache at 1, 2, 4, 6 and 16 columns. Against the dense route the tiled route is exact to the bf16 output for the integer codecs:

| storage | max_abs at 16 columns |
|---|---|
| int8 | 4.9e-4 |
| rk8v4 | 3.8e-6 |
| rk4v4 / rk4v4-e8 | 3.1e-5 |
| rk2v4-e8 | 1.2e-4 |
| fp8 | 7.0e-2, i.e. one e4m3 quantum (2^-3) at an output of 1.2 |

With the merge in place the default gate admits every column count, and the serving path measures, rk4v4-e8 at a 10 223-token prompt with MTP:

| | before the fix | after |
|---|---|---|
| first (cold) request decode | 56 tok/s, 0 drafts of 87 | **164 tok/s, 53 of 122** |
| prefix-cached request decode | 126-143 tok/s | **184 tok/s, 61 of 122** |
| prefill | 3.9-4.0k tok/s | 4.0k tok/s |

Two lessons worth keeping: an op that returns early on one dispatch path needs the same completion step on every path, and a text comparison is not a correctness check when the same answer can come from a stale buffer.
The A/B test also covers a selection whose tail is the round's own rows, which is where the two routes can legitimately differ. For int8 they agree exactly (max_abs 1.2e-4 at 16 columns) because its dense split kernel reads those rows from the cache just as the tiled path does. For fp8 they do not, and the difference is a source choice rather than a tiling defect: the fp8 split kernel takes the chunk's own rows from the raw bf16 `new_k`/`new_v`, while the tiled path takes them from the quantized cache. At e4m3's resolution that reaches half the value, so the case is asserted for int8 only and the fp8 precision nuance is recorded here: the tiled route is slightly coarser on the current chunk's rows than the fp8 dense route was, which is the same choice prefill has always made.

## 23. Runtime configuration comes only from startup flags (2026-12-13)

Five switches reached the engine through the environment instead of the command line. They were
diagnostic scaffolding: invisible to `--help`, untestable without shell state, and able to change a
shipped binary's behaviour from outside the configuration the operator passed at startup. All five
are gone, and nothing in `src/` reads them again.

| switch | what it did | where the capability lives now |
|---|---|---|
| `NINFER_SPARSE_PREFILL_DENSE` | sent quantized KV back to the dense sparse-attention route | deleted; the tiled route is the only one the op takes |
| `NINFER_SPARSE_TILED_ALL` | forced every column count into the tiled route | deleted; the gate admits every column count |
| `NINFER_SPARSE_TILED_DECODE` | admitted a decode round to the tiled route | deleted, same reason |
| `NINFER_PROFILE_DECODE` | per-decode-stage CUDA-event split | deleted; §19 keeps the measurement it produced |
| `NINFER_INDEXER_SLICE_BYTES` | overrode the indexer score-plane slice budget | deleted; the budget is the `kScorePlaneBudgetBytes` constant |

The A/B the first three existed for is now expressed where it belongs, in the op test:
`tests/ops/test_sparse_attention_quant_ab.cpp` calls `detail::sparse_attention_launch` for the dense
reference and `detail::sparse_attention_chunk_quant_launch` (or the int8 chunk launcher) for the
tiled route, on the same cache contents, and compares the two outputs. That is a stronger contract
than the switch was: it states which kernels are being compared instead of which environment the
process happened to inherit.

The pattern to avoid, in one sentence: an environment variable that only means something to the
person who set it is configuration debt, and it hides a capability the CLI never advertises.