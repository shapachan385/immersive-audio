#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""离线算好每个模式的标定常量，写进 immersive/calib.json（启动即用，免预热）。"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from immersive import brir as brirmod, engine as eng


def main():
    out = {}
    for m in eng.ORDER[1:]:
        spec = eng._spec(m)
        eng._calibrate(spec)
        out[m] = dict(v=eng.CALIB_VERSION,
                      late_gain=round(spec['late_gain'], 6),
                      cal=round(spec['cal'], 6),
                      drr=round(spec['drr'], 3),
                      band_gains=[round(g, 4) for g in spec.get('band_gains',
                                                                  [1, 1, 1, 1])])
        print(f"syn/{m:<8} late_gain={spec['late_gain']:.4f} cal={spec['cal']:.4f} "
              f"drr={spec['drr']:+.1f}")

        for hm in brirmod.list_heads():
            h = hm['id']
            mspec = eng._spec_measured(m, head=h)
            if mspec is not None:
                eng._calibrate_measured(mspec)
                out[f'm:{h}:{m}'] = dict(v=eng.CALIB_VERSION,
                                         cal=round(mspec['cal'], 6),
                                         drr=round(mspec['drr'], 3))
                print(f"msr/{h:<8}/{m:<8} cal={mspec['cal']:.4f} drr={mspec['drr']:+.1f} "
                      f"(eg={mspec['early_gain']:.2f}, lg={mspec['late_gain_brir']:.2f})")
    with open(eng.CALIB_FILE, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('写入', eng.CALIB_FILE)


if __name__ == '__main__':
    main()
