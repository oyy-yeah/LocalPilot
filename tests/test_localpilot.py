"""LocalPilot 单元测试：python -m unittest discover -s tests -v"""
import unittest

from localpilot.diagnose import diagnose, recommend_num_ctx, render_modelfile
from localpilot.hardware import parse_nvidia_smi_csv

GIB = 1024**3


class TestHardwareParse(unittest.TestCase):
    def test_parse_4060(self):
        text = "NVIDIA GeForce RTX 4060 Laptop GPU, 8188, 7297, 42, 61, 58.20"
        gpus = parse_nvidia_smi_csv(text)
        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0].vram_total_mib, 8188)
        self.assertEqual(gpus[0].vram_used_mib, 7297)
        self.assertEqual(gpus[0].vram_free_mib, 891)


class TestDiagnose(unittest.TestCase):
    def test_day2_overflow_case(self):
        """实测案例：40960 上下文，11 GiB 总占用，46% 层卸载到 CPU。"""
        result = diagnose(
            vram_total_mib=8188,
            vram_used_mib=7297,
            model_name="qwen3-8b-q4",
            weights_bytes=int(5.03 * GIB),
            size_bytes=int(11 * GIB),
            size_vram_bytes=int(11 * 0.54 * GIB),
            num_ctx=40960,
            eval_tokens_per_sec=13.11,
        )
        self.assertEqual(result.level, "critical")
        self.assertAlmostEqual(result.cpu_offload_ratio, 0.46, places=2)
        self.assertEqual(result.recommended_num_ctx, 8192)

    def test_healthy_case(self):
        result = diagnose(
            vram_total_mib=8188,
            vram_used_mib=6200,
            model_name="qwen3-8b-q4",
            weights_bytes=int(5.03 * GIB),
            size_bytes=int(6.2 * GIB),
            size_vram_bytes=int(6.2 * GIB),
            num_ctx=8192,
            eval_tokens_per_sec=43.56,
        )
        self.assertEqual(result.level, "ok")
        self.assertEqual(result.cpu_offload_ratio, 0.0)

    def test_recommend_ctx_budget(self):
        kv_per_token = (11 - 5.03) * GIB / 40960
        self.assertEqual(
            recommend_num_ctx(
                8188 * 1024**2,
                5027783488,
                kv_per_token,
                other_used_bytes=int(1.6 * GIB),
            ),
            8192,
        )

    def test_16384_overflow_case(self):
        """实测：16384 上下文 18% 层卸载，24.74 tok/s，应推荐回 8192。"""
        result = diagnose(
            vram_total_mib=8188,
            vram_used_mib=7649,
            model_name="qwen3-8b-q4",
            weights_bytes=5027783488,
            size_bytes=7649141717,
            size_vram_bytes=6305150402,
            num_ctx=16384,
            eval_tokens_per_sec=24.74,
        )
        self.assertEqual(result.level, "warn")
        self.assertEqual(result.recommended_num_ctx, 8192)

    def test_8192_no_longer_recommends_16384(self):
        """计入其他程序显存占用后，8192 健康配置不应再误推 16384。"""
        result = diagnose(
            vram_total_mib=8188,
            vram_used_mib=7291,
            model_name="qwen3-8b-q4",
            weights_bytes=5027783488,
            size_bytes=5988784536,
            size_vram_bytes=5988784536,
            num_ctx=8192,
            eval_tokens_per_sec=43.88,
        )
        self.assertEqual(result.level, "ok")
        self.assertEqual(result.recommended_num_ctx, 8192)

    def test_modelfile(self):
        text = render_modelfile("qwen3:8b", 8192)
        self.assertIn("FROM qwen3:8b", text)
        self.assertIn("PARAMETER num_ctx 8192", text)


if __name__ == "__main__":
    unittest.main()


class QuantCompareTest(unittest.TestCase):
    def test_q5_still_on_gpu(self):
        from localpilot.quant import compare_rows
        rows = [
            {"model": "q4", "eval_tokens_per_sec": 43.88, "cpu_offload_ratio": 0.0},
            {"model": "q5", "eval_tokens_per_sec": 38.0, "cpu_offload_ratio": 0.0},
        ]
        result = compare_rows(rows)
        self.assertEqual(result["fastest"], "q4")
        self.assertEqual(result["all_on_gpu"], ["q4", "q5"])
        self.assertIn("-13.4%", result["verdict"])

    def test_overflow_warns(self):
        from localpilot.quant import compare_rows
        rows = [
            {"model": "q4", "eval_tokens_per_sec": 43.88, "cpu_offload_ratio": 0.0},
            {"model": "q8", "eval_tokens_per_sec": 15.0, "cpu_offload_ratio": 0.4},
        ]
        self.assertIn("溢出显存", compare_rows(rows)["verdict"])


class PageScriptTest(unittest.TestCase):
    def test_no_literal_newline_in_js_strings(self):
        from localpilot.web import PAGE
        self.assertNotIn("join('\n')", PAGE)
        self.assertIn(r"join('\n')", PAGE)


class LedgerTest(unittest.TestCase):
    def test_ledger_rows(self):
        from localpilot import ledger
        rows = ledger.build_ledger(vram_total_mib=8188, vram_used_mib=7359,
                                   weights_bytes=5029118464, size_bytes=5988784536,
                                   size_vram_bytes=5988784536, num_ctx=8192)
        self.assertEqual([r["kind"] for r in rows], ["实测", "估算", "预留", "实测"])
        self.assertEqual(rows[0]["mib"], 4796)
        self.assertIn("显存账本", ledger.render_text(rows, 8188))
        self.assertIn("<svg", ledger.render_svg(rows, 8188, "显存账本", "结论"))


class SweepPageTest(unittest.TestCase):
    def test_sweep_field_name(self):
        from localpilot.web import PAGE
        self.assertIn("d.sweep.map", PAGE)


class ApiFieldContractTest(unittest.TestCase):
    """前后端字段名对齐：utilization_pct / best_quant 两次 undefined 的回归防线。"""

    def test_page_reads_backend_field_names(self):
        from localpilot.web import PAGE
        self.assertIn("r.best_quant", PAGE)
        self.assertIn("g.utilization_pct", PAGE)
        self.assertNotIn("r.quant+'", PAGE)

    def test_missing_values_render_dash_not_undefined(self):
        from localpilot.web import PAGE
        # 利用率条、量化显存、预判未知状态都有兜底
        self.assertIn("(g.utilization_pct??g.util_percent)??'—'", PAGE)
        self.assertIn("r.vram_mib??'—'", PAGE)
        self.assertIn("mark?mark+", PAGE)
        # 接口报错时量化页不空白崩溃
        self.assertIn("if(d.error||!d.rows", PAGE)

    def test_machine_cache_versioned(self):
        from localpilot.web import PAGE
        self.assertIn("localpilot-machine-v2", PAGE)
        self.assertNotIn("'localpilot-machine'", PAGE)

    def test_quant_row_uses_gpu_and_weights_not_bench(self):
        from types import SimpleNamespace

        from localpilot.web import _quant_row
        bench = SimpleNamespace(eval_tokens_per_sec=40.89,
                                cpu_offload_ratio=0.0,
                                size_bytes=5988784536)  # 含 KV 的总占用
        gpu = SimpleNamespace(vram_used_mib=7291)
        row = _quant_row("modelscope.cn/Qwen/Qwen3-8B-GGUF:Q4_K_M",
                         bench, 5029118464, gpu)
        self.assertEqual(row["model"], "Qwen3-8B Q4_K_M")
        self.assertEqual(row["vram_mib"], 7291)
        self.assertEqual(row["weights_gib"], 4.68)
        self.assertEqual(row["gpu"], 100)


class CloudEmptyContentTest(unittest.TestCase):
    """2026-12-23 实测：--explain 返回空正文且不报错，不能再静默。"""

    def _run_chat(self, responses):
        import io
        import json
        import os
        from unittest import mock

        from localpilot import cloud

        payloads = []

        def fake_urlopen(req, timeout=None):
            payloads.append(json.loads(req.data.decode("utf-8")))
            body = json.dumps(responses.pop(0)).encode("utf-8")
            return io.BytesIO(body)

        with mock.patch.dict(os.environ, {"OPENCSG_API_KEY": "test-key"}), \
                mock.patch.object(cloud.urllib.request, "urlopen", fake_urlopen), \
                mock.patch.object(cloud, "_log"):
            try:
                return cloud.chat("解释量化取舍"), payloads
            except cloud.CloudError as exc:
                return exc, payloads

    def test_empty_content_retries_with_bigger_budget(self):
        result, payloads = self._run_chat([
            {"choices": [{"finish_reason": "length",
                          "message": {"content": "",
                                      "reasoning_content": "思考中"}}],
             "usage": {"completion_tokens": 800}},
            {"choices": [{"finish_reason": "stop",
                          "message": {"content": "Q4 更适合 8GB 显卡。"}}],
             "usage": {"completion_tokens": 20}},
        ])
        self.assertEqual(result["content"], "Q4 更适合 8GB 显卡。")
        self.assertEqual([p["max_tokens"] for p in payloads], [800, 2400])

    def test_still_empty_raises_instead_of_silent_blank(self):
        from localpilot import cloud

        result, payloads = self._run_chat([
            {"choices": [{"finish_reason": "length",
                          "message": {"content": ""}}]},
            {"choices": [{"finish_reason": "length",
                          "message": {"content": "  "}}]},
        ])
        self.assertIsInstance(result, cloud.CloudError)
        self.assertIn("空正文", str(result))
        self.assertEqual(len(payloads), 2)
