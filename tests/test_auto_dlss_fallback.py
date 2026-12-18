import torch

import advanced_nodes


def test_auto_backend_falls_back_when_dlss_plugin_loads_but_inference_fails(monkeypatch):
    image = torch.rand(1, 16, 20, 3)
    calls = []

    monkeypatch.setattr(
        advanced_nodes, "inspect_dlss_nr",
        lambda *args, **kwargs: {"ready": True, "report": "DLSS plugin preflight passed"},
    )

    def broken_dlss(*args, **kwargs):
        raise RuntimeError("native inference failed")

    def comfy_model(*args, **kwargs):
        calls.append(kwargs)
        return image.clone(), "Comfy model completed"

    monkeypatch.setattr(advanced_nodes, "run_dlss_nr", broken_dlss)
    monkeypatch.setattr(advanced_nodes, "_comfy_image_inference", comfy_model)
    monkeypatch.setattr(
        advanced_nodes, "hardware_info",
        lambda: {"name": "AMD Radeon test", "device": "cuda:0", "vendor": "AMD"},
    )

    out, report = advanced_nodes.FlashNeuralRenderAuto().render(
        image, "Auto (DLSS NR if supported)", 1, 10, 4.0, "euler", "normal", 0.3,
        "Disabled", 0, 0.7, 0.8, 1.0, -1.0, False,
        model=object(), vae=object(), positive=["positive"], negative=["negative"],
    )
    assert torch.equal(out, image)
    assert calls
    assert "ComfyUI diffusion-model fallback" in report
    assert "native inference failed" in report
