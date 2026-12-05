from types import SimpleNamespace

from clipdod.elastic.configs import (
    ELASTIC_METHODS,
    eval_grid,
    sample_configs,
    width_of,
)


def main():
    args = SimpleNamespace(
        seed=0, widths="0.25,0.5,0.75,1.0", w_min=0.25, num_sample=4,
        prog_epochs=10, matformer_scales="0.125,0.25,0.5,1.0",
        fjord_p="0.2,0.4,0.6,0.8,1.0", fjord_continuous=False,
        elastic_depth=12,
    )

    snn = sample_configs("snn", 0, 0, args)
    assert len(snn) == 4 and snn[0].embed_mult == 1.0
    assert all(c.embed_mult == c.mlp_mult == c.head_mult for c in snn)
    assert all(c.round_mode == "floor" for c in snn)

    us = sample_configs("usnet", 0, 0, args)
    assert len(us) == 4 and us[0].embed_mult == 1.0
    assert abs(us[1].embed_mult - args.w_min) < 1e-9
    assert all(c.round_mode == "make_div" for c in us)

    ofa0 = sample_configs("ofa", 0, 0, args)
    assert len(ofa0) == 1 and ofa0[0].embed_mult == 1.0
    ofa5 = sample_configs("ofa", 5, 0, args)
    assert any(c.layer_mults is not None and len(c.layer_mults) == 12 for c in ofa5)
    ofa9 = sample_configs("ofa", 9, 0, args)
    lows = [min(c.layer_mults) if c.layer_mults else min(c.mlp_mult, c.head_mult)
            for c in ofa9]
    assert min(lows) >= 0.25 - 1e-9

    mat = sample_configs("matformer", 0, 0, args)
    assert len(mat) == 1 and mat[0].embed_mult == 1.0 and mat[0].head_mult == 1.0
    assert mat[0].mlp_mult in (0.125, 0.25, 0.5, 1.0)

    fj = sample_configs("fjord", 0, 0, args)
    assert len(fj) == 1 and fj[0].embed_mult == fj[0].mlp_mult == fj[0].head_mult
    assert fj[0].round_mode == "ceil"

    assert width_of(768, 0.2, "ceil") == 154
    assert width_of(64, 0.2, "ceil") == 13
    assert width_of(3072, 0.2, "ceil") == 615
    assert width_of(512, 0.2, "ceil") == 103
    assert width_of(2048, 0.2, "ceil") == 410
    assert width_of(768, 0.5, "floor") == 384
    assert width_of(768, 0.5, "make_div") == 384

    for method in ELASTIC_METHODS:
        assert len(eval_grid(method, args)) >= 4
    print("test_elastic_configs OK")


if __name__ == "__main__":
    main()
