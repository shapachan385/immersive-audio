# -*- coding: utf-8 -*-
"""
沉浸声桌面控制台 UI：
  * 极简高对比浅色画布 + 纯白圆角卡片 + 曜石黑焦点状态 + 柔和微图标徽章
  * 虚拟声场空间雷达 + 16 段实时平滑频谱曲线 + 四维声学微调
  * 双向系统音量联动、输出/回环设备切换与内置声场试听
"""

import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>沉浸声</title>
<style>
*{box-sizing:border-box;margin:0;padding:0;user-select:none;-webkit-user-select:none}
:root{
  --canvas:#F4F5F7;
  --surface:#FFFFFF;
  --well:#F6F7F9;
  --well-hover:#EEF0F4;
  --ink:#111317;
  --ink-2:#3A404D;
  --muted:#78808E;
  --faint:#A4ACB9;
  --line:#E8EBF0;
  --obsidian:#111317;
  --obsidian-2:#1E222A;
  --emerald:#12B76A;
  --emerald-soft:rgba(18,183,106,0.12);
  --amber:#F59E0B;
  --amber-soft:rgba(245,158,11,0.12);
  --rose:#EF4444;
  --rose-soft:rgba(239,68,68,0.11);
  --tint-peach:#FFF2E5;
  --tint-lavender:#EEF0FF;
  --tint-mint:#E8F8F0;
  --tint-slate:#EEF1F6;
  --r-xl:22px;
  --r-lg:16px;
  --r-md:12px;
  --shadow:0 2px 12px rgba(17,19,23,0.035), 0 1px 2px rgba(17,19,23,0.04);
  /* 物理动效缓动令牌 */
  --ease-out:cubic-bezier(0.23, 1, 0.32, 1);
  --ease-in-out:cubic-bezier(0.645, 0.045, 0.355, 1);
  --ease-exit:cubic-bezier(0.5, 0, 0.75, 0);
}
html,body{
  height:100%;
  background:var(--canvas);
  color:var(--ink);
  font:13.5px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
  -webkit-font-smoothing:antialiased;
}
body{
  padding:16px 20px 18px;
  display:flex;
  justify-content:center;
  overflow-y:auto;
}
.shell{
  width:100%;
  max-width:1120px;
  min-height:100%;
  display:flex;
  flex-direction:column;
  gap:14px;
}

/* 顶部导航栏 */
.header{
  background:var(--surface);
  border:1px solid var(--line);
  border-radius:99px;
  padding:7px 10px 7px 16px;
  display:flex;
  align-items:center;
  justify-content:space-between;
  gap:12px;
  box-shadow:var(--shadow);
  flex-shrink:0;
}
.brand{
  display:flex;
  align-items:center;
  gap:10px;
}
.brand-logo{
  width:32px;height:32px;border-radius:50%;
  background:var(--obsidian);
  color:#fff;
  display:flex;align-items:center;justify-content:center;
  flex-shrink:0;
}
.brand-name{
  font-size:15px;
  font-weight:700;
  letter-spacing:-0.2px;
  color:var(--ink);
}
.ver-pill{
  font-size:11px;
  font-weight:600;
  color:var(--muted);
  background:var(--well);
  padding:2px 8px;
  border-radius:99px;
  font-variant-numeric:tabular-nums;
}

.view-tabs{
  display:flex;
  align-items:center;
  background:var(--well);
  padding:3px;
  border-radius:99px;
  gap:2px;
}
.view-tab{
  height:32px;
  padding:0 16px;
  border:none;
  border-radius:99px;
  background:transparent;
  color:var(--muted);
  font:inherit;
  font-size:12.5px;
  font-weight:600;
  cursor:pointer;
  transition:transform 140ms var(--ease-out), background-color 180ms var(--ease-out), color 180ms var(--ease-out);
}
.view-tab:hover{color:var(--ink)}
.view-tab:active{transform:scale(0.97)}
.view-tab.active{
  background:var(--obsidian);
  color:#fff;
  box-shadow:0 2px 8px rgba(17,19,23,0.14);
}

.header-actions{
  display:flex;
  align-items:center;
  gap:8px;
}
.pill-btn{
  height:36px;
  padding:0 15px;
  border-radius:99px;
  border:1px solid var(--line);
  background:var(--surface);
  color:var(--ink);
  font:inherit;
  font-size:12.5px;
  font-weight:600;
  display:inline-flex;
  align-items:center;
  gap:7px;
  cursor:pointer;
  transition:transform 140ms var(--ease-out), background-color 160ms var(--ease-out), border-color 160ms var(--ease-out), color 160ms var(--ease-out);
}
.pill-btn:hover{background:var(--well)}
.pill-btn:active{transform:scale(0.97)}
.pill-btn.playing{
  background:var(--obsidian);
  border-color:var(--obsidian);
  color:#fff;
}
.pill-btn:disabled{opacity:.45;cursor:not-allowed;transform:none}

.power-btn{
  height:36px;
  padding:0 18px;
  border-radius:99px;
  border:none;
  background:var(--well);
  color:var(--ink);
  font:inherit;
  font-size:12.5px;
  font-weight:700;
  display:inline-flex;
  align-items:center;
  gap:8px;
  cursor:pointer;
  transition:transform 140ms var(--ease-out), background-color 180ms var(--ease-out), color 180ms var(--ease-out), box-shadow 220ms var(--ease-out);
}
.power-btn:hover{background:#E6E9EF}
.power-btn:active{transform:scale(0.97)}
.power-btn.on{
  background:var(--obsidian);
  color:#fff;
  box-shadow:0 4px 14px rgba(17,19,23,0.18);
}
.power-btn:disabled{opacity:.5;cursor:not-allowed;transform:none}
.live-dot{
  width:8px;height:8px;border-radius:50%;
  background:var(--faint);
  transition:background-color 200ms var(--ease-out), box-shadow 240ms var(--ease-out);
}
@keyframes livePulse{
  0%,100%{box-shadow:0 0 0 3px rgba(18,183,106,0.28)}
  50%{box-shadow:0 0 0 6px rgba(18,183,106,0.08)}
}
.power-btn.on .live-dot{
  background:var(--emerald);
  animation:livePulse 2.4s var(--ease-in-out) infinite;
}

/* 紧凑状态提示条（仅在异常或缺失驱动时出现） */
.alert-bar{
  display:none;
  align-items:center;
  justify-content:space-between;
  gap:12px;
  padding:10px 16px;
  border-radius:var(--r-md);
  background:var(--surface);
  border:1px solid var(--line);
  box-shadow:var(--shadow);
  font-size:12.5px;
}
.alert-bar.show{display:flex}
.alert-bar.warn{border-color:#FDE68A;background:#FFFBEB;color:#92400E}
.alert-bar.err{border-color:#FECACA;background:#FEF2F2;color:#991B1B}
.alert-left{display:flex;align-items:center;gap:9px;font-weight:600}
.alert-btn{
  height:28px;
  padding:0 12px;
  border-radius:99px;
  border:none;
  background:var(--obsidian);
  color:#fff;
  font:inherit;
  font-size:12px;
  font-weight:600;
  cursor:pointer;
}
.alert-btn:disabled{opacity:.5;cursor:not-allowed}

/* 视图切换（平滑淡入微升，仅走 compositor 属性） */
@keyframes paneEnter{
  from{opacity:0;transform:translateY(6px)}
  to{opacity:1;transform:translateY(0)}
}
.view-pane{display:none;flex:1;min-height:0}
.view-pane.active{
  display:flex;flex-direction:column;gap:14px;
  animation:paneEnter 200ms var(--ease-out);
}

/* 主控制台网格 */
.console-grid{
  flex:1;
  min-height:0;
  display:grid;
  grid-template-columns:minmax(336px,388px) 1fr;
  gap:14px;
}
@media(max-width:820px){
  .console-grid{grid-template-columns:1fr}
}

.col-stack{
  display:flex;
  flex-direction:column;
  gap:14px;
  min-height:0;
}

.card{
  background:var(--surface);
  border:1px solid var(--line);
  border-radius:var(--r-xl);
  padding:18px;
  box-shadow:var(--shadow);
  display:flex;
  flex-direction:column;
}
.card-head{
  display:flex;
  align-items:center;
  justify-content:space-between;
  gap:10px;
  margin-bottom:12px;
}
.card-title{
  font-size:14px;
  font-weight:700;
  letter-spacing:-0.1px;
  color:var(--ink);
}
.card-meta{
  font-size:11.5px;
  font-weight:600;
  color:var(--muted);
  font-variant-numeric:tabular-nums;
}

/* 聆听模式网格 */
.mode-grid{
  display:grid;
  grid-template-columns:1fr 1fr;
  gap:8px;
}
.mode-card{
  display:flex;
  align-items:center;
  gap:11px;
  padding:11px 12px;
  border-radius:var(--r-lg);
  border:1px solid transparent;
  background:var(--well);
  color:var(--ink);
  cursor:pointer;
  text-align:left;
  transition:transform 140ms var(--ease-out), background-color 180ms var(--ease-out), color 180ms var(--ease-out), box-shadow 220ms var(--ease-out);
}
.mode-card:hover{background:var(--well-hover);transform:translateY(-1px)}
.mode-card:active{transform:scale(0.97)}
.mode-card.on{
  background:var(--obsidian);
  color:#fff;
  box-shadow:0 6px 18px rgba(17,19,23,0.16);
}
.mode-card.on:hover{background:var(--obsidian-2);transform:translateY(-1px)}
.mode-ico{
  width:34px;height:34px;
  border-radius:10px;
  display:flex;align-items:center;justify-content:center;
  flex-shrink:0;
  color:var(--ink);
  transition:transform 200ms var(--ease-out), background-color 180ms var(--ease-out), color 180ms var(--ease-out);
}
.mode-card.on .mode-ico{transform:scale(1.04)}
.mode-ico.t-slate{background:var(--tint-slate)}
.mode-ico.t-peach{background:var(--tint-peach)}
.mode-ico.t-mint{background:var(--tint-mint)}
.mode-ico.t-lavender{background:var(--tint-lavender)}
.mode-card.on .mode-ico{
  background:rgba(255,255,255,0.14);
  color:#fff;
}
.mode-txt{min-width:0;flex:1}
.mode-name{
  font-size:13.5px;
  font-weight:700;
  line-height:1.25;
  white-space:nowrap;
  overflow:hidden;
  text-overflow:ellipsis;
}
.mode-sub{
  font-size:11px;
  color:var(--muted);
  margin-top:2px;
  font-variant-numeric:tabular-nums;
}
.mode-card.on .mode-sub{color:rgba(255,255,255,0.68)}

/* 耳机匹配 */
.hp-list{
  display:flex;
  flex-wrap:wrap;
  gap:7px;
}
.hp-pill{
  height:31px;
  padding:0 12px;
  border-radius:99px;
  border:1px solid transparent;
  background:var(--well);
  color:var(--ink-2);
  font:inherit;
  font-size:12px;
  font-weight:600;
  cursor:pointer;
  transition:.15s;
}
.hp-pill:hover{background:var(--well-hover);color:var(--ink)}
.hp-pill.on{
  background:var(--obsidian);
  color:#fff;
}

/* v5.0 内核切换胶囊 + 耳机多段 PEQ 控制 + 轻量弹窗 */
.seg-switch{
  display:inline-flex;
  background:var(--well);
  padding:2px;
  border-radius:99px;
  gap:2px;
}
.seg-btn{
  height:24px;
  padding:0 10px;
  border:none;
  border-radius:99px;
  background:transparent;
  color:var(--muted);
  font:inherit;
  font-size:11.5px;
  font-weight:600;
  cursor:pointer;
  transition:.15s;
}
.seg-btn:hover{color:var(--ink)}
.seg-btn.on{background:var(--obsidian);color:#fff}

.hp-ctrl-row{
  display:flex;
  align-items:center;
  gap:8px;
  margin-top:9px;
  padding:7px 10px;
  border-radius:var(--r-md);
  background:var(--well);
}
.hp-ctrl-lbl{
  font-size:11.5px;
  font-weight:600;
  color:var(--muted);
  white-space:nowrap;
}
.hp-ctrl-val{
  min-width:34px;
  text-align:right;
  font-size:11.5px;
  font-weight:700;
  font-variant-numeric:tabular-nums;
}
.mini-btn{
  height:24px;
  padding:0 9px;
  border-radius:99px;
  border:1px solid var(--line);
  background:var(--surface);
  color:var(--ink-2);
  font:inherit;
  font-size:11px;
  font-weight:600;
  cursor:pointer;
  transition:.15s;
  white-space:nowrap;
}
.mini-btn:hover{border-color:var(--obsidian);color:var(--ink)}
.mini-btn.danger:hover{border-color:var(--rose);color:var(--rose)}

.brir-bar{
  display:flex;
  align-items:center;
  flex-wrap:wrap;
  gap:8px;
  margin-bottom:12px;
}
.brir-src{
  font-size:11.5px;
  color:var(--muted);
  margin-bottom:10px;
}

.modal-mask{
  position:fixed;
  inset:0;
  background:rgba(17,19,23,0.38);
  backdrop-filter:blur(4px);
  -webkit-backdrop-filter:blur(4px);
  display:flex;
  align-items:center;
  justify-content:center;
  z-index:99;
  padding:16px;
  opacity:0;
  visibility:hidden;
  pointer-events:none;
  transition:opacity 160ms var(--ease-exit), visibility 160ms var(--ease-exit);
}
.modal-mask.show{
  opacity:1;
  visibility:visible;
  pointer-events:auto;
  transition:opacity 220ms var(--ease-out), visibility 220ms var(--ease-out);
}
.modal-box{
  width:100%;
  max-width:460px;
  background:var(--surface);
  border:1px solid var(--line);
  border-radius:var(--r-xl);
  padding:18px;
  box-shadow:0 20px 48px rgba(17,19,23,0.20);
  display:flex;
  flex-direction:column;
  gap:10px;
  opacity:0;
  transform:translateY(8px) scale(0.95);
  transition:transform 150ms var(--ease-exit), opacity 150ms var(--ease-exit);
}
.modal-mask.show .modal-box{
  opacity:1;
  transform:translateY(0) scale(1);
  transition:transform 240ms var(--ease-out), opacity 220ms var(--ease-out);
}
.seg-btn:active,.hp-pill:active,.mini-btn:active,.pri-btn:active,.mute-btn:active,.reset-btn:active{
  transform:scale(0.96);
}

/* Sonner 风格轻量反馈气泡 */
.toast{
  position:fixed;
  left:50%;
  bottom:18px;
  transform:translate(-50%, 14px) scale(0.95);
  background:var(--obsidian);
  color:#fff;
  font-size:12px;
  font-weight:600;
  padding:8px 15px;
  border-radius:99px;
  box-shadow:0 10px 28px rgba(17,19,23,0.22);
  opacity:0;
  pointer-events:none;
  z-index:120;
  transition:transform 180ms var(--ease-exit), opacity 180ms var(--ease-exit);
}
.toast.show{
  opacity:1;
  transform:translate(-50%, 0) scale(1);
  transition:transform 260ms var(--ease-out), opacity 220ms var(--ease-out);
}

@media (prefers-reduced-motion: reduce){
  *,*::before,*::after{
    animation-duration:0.01ms !important;
    animation-iteration-count:1 !important;
    transition-duration:100ms !important;
  }
  .mode-card:hover,.mode-card:active,.modal-box,.toast{transform:none !important}
}
.modal-input,.modal-ta{
  width:100%;
  border:1px solid var(--line);
  border-radius:var(--r-md);
  background:var(--well);
  color:var(--ink);
  font:inherit;
  font-size:12px;
  padding:8px 10px;
  outline:none;
}
.modal-ta{
  min-height:140px;
  font-family:ui-monospace,SFMono-Regular,Consolas,monospace;
  resize:vertical;
}
.modal-input:focus,.modal-ta:focus{border-color:var(--obsidian);background:#fff}
.modal-foot{
  display:flex;
  align-items:center;
  justify-content:space-between;
  gap:8px;
  margin-top:4px;
}
.modal-msg{font-size:11.5px;color:var(--rose)}
.modal-actions{display:flex;gap:8px}
.pri-btn{
  height:32px;
  padding:0 14px;
  border:none;
  border-radius:99px;
  background:var(--obsidian);
  color:#fff;
  font:inherit;
  font-size:12px;
  font-weight:600;
  cursor:pointer;
}
.pri-btn:hover{background:var(--obsidian-2)}

/* 输出与音量 */
.select-wrap{
  position:relative;
  display:flex;
  align-items:center;
}
.clean-select{
  width:100%;
  height:38px;
  padding:0 32px 0 12px;
  border-radius:var(--r-md);
  border:1px solid var(--line);
  background:var(--well);
  color:var(--ink);
  font:inherit;
  font-size:12.5px;
  font-weight:600;
  outline:none;
  appearance:none;
  -webkit-appearance:none;
  cursor:pointer;
  transition:.15s;
}
.clean-select:hover{border-color:#D2D7E0}
.clean-select:focus{border-color:var(--obsidian);background:#fff}
.select-caret{
  position:absolute;
  right:11px;
  pointer-events:none;
  color:var(--muted);
}

.vol-row{
  display:flex;
  align-items:center;
  gap:10px;
  margin-top:12px;
  padding:8px 12px;
  border-radius:var(--r-md);
  background:var(--well);
}
.mute-btn{
  width:30px;height:30px;
  border-radius:9px;
  border:none;
  background:var(--surface);
  color:var(--ink);
  display:flex;align-items:center;justify-content:center;
  cursor:pointer;
  flex-shrink:0;
  box-shadow:0 1px 3px rgba(0,0,0,0.06);
  transition:.15s;
}
.mute-btn:hover{background:#E8EBF0}
.mute-btn.muted{
  background:var(--obsidian);
  color:#fff;
}
.vol-val{
  min-width:40px;
  text-align:right;
  font-size:12.5px;
  font-weight:700;
  font-variant-numeric:tabular-nums;
}

.route-chip{
  display:inline-flex;
  align-items:center;
  gap:6px;
  font-size:11.5px;
  font-weight:600;
  padding:3px 9px;
  border-radius:99px;
  background:var(--well);
  color:var(--muted);
}
.route-chip i{
  width:6px;height:6px;border-radius:50%;
  background:var(--faint);
}
.route-chip.routed{
  background:var(--emerald-soft);
  color:#087443;
}
.route-chip.routed i{background:var(--emerald)}

/* 自定义滑块 */
input[type=range]{
  -webkit-appearance:none;
  width:100%;
  height:5px;
  border-radius:99px;
  background:#DFE3EC;
  outline:none;
  cursor:pointer;
}
input[type=range]::-webkit-slider-thumb{
  -webkit-appearance:none;
  width:15px;height:15px;border-radius:50%;
  background:var(--obsidian);
  border:2.5px solid #fff;
  box-shadow:0 1px 5px rgba(17,19,23,0.28);
  transition:transform .12s;
}
input[type=range]::-webkit-slider-thumb:hover{transform:scale(1.12)}

/* 右栏：声场雷达 + 实时频谱 */
.viz-card{
  flex:1;
  min-height:0;
  display:flex;
  flex-direction:column;
}
.viz-split{
  flex:1;
  min-height:240px;
  display:grid;
  grid-template-columns:1fr 1.15fr;
  gap:14px;
}
@media(max-width:740px){
  .viz-split{grid-template-columns:1fr}
}
.viz-well{
  background:var(--well);
  border-radius:var(--r-lg);
  padding:14px;
  display:flex;
  flex-direction:column;
  position:relative;
  min-height:220px;
}
.viz-label-row{
  display:flex;
  align-items:center;
  justify-content:space-between;
  margin-bottom:6px;
  z-index:2;
}
.viz-label{
  font-size:12px;
  font-weight:700;
  color:var(--ink-2);
}
.viz-badge{
  font-size:11px;
  font-weight:600;
  color:var(--muted);
  background:var(--surface);
  padding:2px 9px;
  border-radius:99px;
  font-variant-numeric:tabular-nums;
}
.canvas-box{
  flex:1;
  min-height:0;
  position:relative;
}
.canvas-box canvas{
  width:100%;
  height:100%;
  display:block;
}

/* 三项紧凑实时遥测 */
.kpi-strip{
  display:grid;
  grid-template-columns:repeat(3,1fr);
  gap:10px;
  margin-top:12px;
}
.kpi-tile{
  background:var(--well);
  border-radius:var(--r-md);
  padding:10px 12px;
  display:flex;
  align-items:center;
  gap:10px;
}
.kpi-ico{
  width:32px;height:32px;border-radius:9px;
  display:flex;align-items:center;justify-content:center;
  flex-shrink:0;
  color:var(--ink);
}
.kpi-ico.peach{background:var(--tint-peach)}
.kpi-ico.lavender{background:var(--tint-lavender)}
.kpi-ico.mint{background:var(--tint-mint)}
.kpi-val{
  font-size:15px;
  font-weight:700;
  line-height:1.15;
  font-variant-numeric:tabular-nums;
}
.kpi-lbl{
  font-size:11px;
  color:var(--muted);
  margin-top:2px;
}

/* 听感微调五栏 */
.tune-grid{
  display:grid;
  grid-template-columns:repeat(5,1fr);
  gap:9px;
}
@media(max-width:780px){
  .tune-grid{grid-template-columns:repeat(2,1fr)}
}
.ear-grid{
  display:grid;
  grid-template-columns:1fr 1fr;
  gap:9px;
}
.ear-card{
  background:var(--well);
  border:1.5px solid transparent;
  border-radius:var(--r-lg);
  padding:11px 12px;
  display:flex;
  flex-direction:column;
  gap:8px;
}
.ear-card.on{border-color:var(--obsidian);background:#fff}
.ear-card-head{display:flex;align-items:center;justify-content:space-between;gap:6px}
.ear-card-title{font-size:13px;font-weight:700;color:var(--ink)}
.ear-card-sub{font-size:11px;color:var(--muted)}
.ear-card-btns{display:flex;gap:6px}
.ear-tip{
  font-size:11.5px;
  color:var(--ink-2);
  background:var(--well);
  padding:9px 11px;
  border-radius:var(--r-md);
  line-height:1.5;
}
.tune-item{
  background:var(--well);
  border:1px solid transparent;
  border-radius:var(--r-lg);
  padding:12px 13px;
  display:flex;
  flex-direction:column;
  gap:10px;
  transition:border-color .15s, background .15s;
}
.tune-item.modified{
  background:var(--surface);
  border-color:var(--obsidian);
}
.tune-top{
  display:flex;
  align-items:baseline;
  justify-content:space-between;
  gap:6px;
}
.tune-name{
  font-size:12px;
  font-weight:600;
  color:var(--muted);
}
.tune-val{
  font-size:14px;
  font-weight:700;
  color:var(--ink);
  font-variant-numeric:tabular-nums;
}
.reset-btn{
  height:28px;
  padding:0 11px;
  border-radius:99px;
  border:1px solid var(--line);
  background:var(--surface);
  color:var(--ink-2);
  font:inherit;
  font-size:11.5px;
  font-weight:600;
  display:inline-flex;
  align-items:center;
  gap:5px;
  cursor:pointer;
  transition:.15s;
}
.reset-btn:hover:not(:disabled){background:var(--well)}
.reset-btn:disabled{opacity:.38;cursor:default}

/* 视图 2：声学与路由 */
.diag-grid{
  display:grid;
  grid-template-columns:1fr 1fr;
  gap:14px;
}
@media(max-width:860px){
  .diag-grid{grid-template-columns:1fr}
}
.chain-flow{
  display:grid;
  grid-template-columns:repeat(4,1fr);
  gap:8px;
  margin-bottom:14px;
}
.chain-node{
  background:var(--well);
  border-radius:var(--r-md);
  padding:10px 10px;
  display:flex;
  flex-direction:column;
  gap:4px;
  border:1px solid transparent;
}
.chain-node.ok{
  border-color:rgba(18,183,106,0.35);
  background:#F3FCF7;
}
.chain-node.active{
  background:var(--obsidian);
  color:#fff;
}
.chain-step{
  font-size:10.5px;
  font-weight:700;
  color:var(--muted);
}
.chain-node.active .chain-step{color:rgba(255,255,255,0.65)}
.chain-name{
  font-size:12.5px;
  font-weight:700;
  white-space:nowrap;
  overflow:hidden;
  text-overflow:ellipsis;
}
.form-row{
  display:grid;
  grid-template-columns:1fr 1fr;
  gap:10px;
}
.field-lbl{
  display:block;
  font-size:11.5px;
  font-weight:600;
  color:var(--muted);
  margin-bottom:5px;
}
.stat-grid{
  display:grid;
  grid-template-columns:repeat(3,1fr);
  gap:10px;
}
.stat-box{
  background:var(--well);
  border-radius:var(--r-md);
  padding:12px;
}
.stat-box b{
  display:block;
  font-size:17px;
  font-weight:700;
  font-variant-numeric:tabular-nums;
}
.stat-box span{
  font-size:11px;
  color:var(--muted);
}
.meter-row{
  display:flex;
  flex-direction:column;
  gap:8px;
  margin-top:12px;
}
.meter-line{
  display:flex;
  align-items:center;
  gap:10px;
  font-size:12px;
  font-weight:700;
  font-variant-numeric:tabular-nums;
}
.meter-line > span:first-child{width:18px;color:var(--muted)}
.meter-line > span:last-child{width:54px;text-align:right}
.meter-track{
  flex:1;
  height:7px;
  border-radius:99px;
  background:var(--well);
  overflow:hidden;
}
.meter-fill{
  height:100%;
  width:0%;
  border-radius:99px;
  background:var(--obsidian);
  transition:width .09s linear;
}
.spk-table{
  width:100%;
  border-collapse:collapse;
  font-size:12px;
  font-variant-numeric:tabular-nums;
}
.spk-table th{
  text-align:left;
  font-size:11px;
  font-weight:600;
  color:var(--muted);
  padding:6px 10px;
  border-bottom:1px solid var(--line);
}
.spk-table td{
  padding:7px 10px;
  border-bottom:1px solid var(--well);
  font-weight:600;
}
.spk-table tr:last-child td{border-bottom:none}
.empty-state{
  padding:22px;
  border-radius:var(--r-md);
  background:var(--well);
  color:var(--muted);
  font-size:12.5px;
  font-weight:600;
  text-align:center;
}
</style>
</head>
<body>
<div class="shell">

  <!-- 顶部栏 -->
  <header class="header">
    <div class="brand">
      <div class="brand-logo" aria-hidden="true">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round">
          <circle cx="12" cy="12" r="3"/>
          <path d="M16.24 7.76a6 6 0 0 1 0 8.48M7.76 16.24a6 6 0 0 1 0-8.48"/>
          <path d="M19.07 4.93a10 10 0 0 1 0 14.14M4.93 19.07a10 10 0 0 1 0-14.14"/>
        </svg>
      </div>
      <span class="brand-name">沉浸声</span>
      <span class="ver-pill" id="verPill">v4.5</span>
    </div>

    <nav class="view-tabs" role="tablist">
      <button class="view-tab active" data-view="console" role="tab">控制台</button>
      <button class="view-tab" data-view="diag" role="tab">声学与路由</button>
    </nav>

    <div class="header-actions">
      <button class="pill-btn" id="previewBtn">
        <svg id="prevIcon" width="13" height="13" viewBox="0 0 24 24" fill="currentColor"><polygon points="6,4 20,12 6,20"/></svg>
        <span id="prevTxt">试听</span>
      </button>
      <button class="power-btn" id="powerBtn">
        <span class="live-dot"></span>
        <span id="powerTxt">开启音效</span>
      </button>
    </div>
  </header>
  <audio id="previewAudio" style="display:none"></audio>

  <!-- 仅在需要处理异常或驱动缺失时显示的提示条 -->
  <div class="alert-bar" id="alertBar">
    <div class="alert-left">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round">
        <circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/>
      </svg>
      <span id="alertTxt"></span>
    </div>
    <button class="alert-btn" id="installVbBtn" style="display:none">安装虚拟声卡</button>
  </div>

  <!-- 视图 1：主控制台 -->
  <main class="view-pane active" id="view-console">
    <div class="console-grid">

      <!-- 左栏：场景 + 耳机 + 输出音量 -->
      <div class="col-stack">
        <section class="card">
          <div class="card-head">
            <span class="card-title">聆听场景</span>
            <div class="seg-switch" id="kernelSwitch" title="切换实测房间 BRIR / 物理合成引擎">
              <button class="seg-btn" data-k="measured">实测房间</button>
              <button class="seg-btn" data-k="synthetic">物理合成</button>
            </div>
          </div>
          <div class="mode-grid" id="modeGrid"></div>
        </section>

        <section class="card">
          <div class="card-head">
            <span class="card-title">耳机适配</span>
            <div style="display:flex;align-items:center;gap:6px">
              <span class="card-meta" id="hpMeta">AutoEQ</span>
              <button class="mini-btn" id="openImportHpBtn" title="粘贴或导入任意耳机 AutoEQ ParametricEQ.txt">+ 导入</button>
              <button class="mini-btn danger" id="delHpBtn" style="display:none" title="删除当前自定义耳机">删</button>
            </div>
          </div>
          <div class="select-wrap">
            <select class="clean-select" id="hpSel"></select>
            <svg class="select-caret" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round">
              <polyline points="6 9 12 15 18 9"/>
            </svg>
          </div>
          <div class="hp-ctrl-row">
            <span class="hp-ctrl-lbl">补偿强度</span>
            <input type="range" id="s-hpstr" min="0" max="100" step="5" value="80">
            <span class="hp-ctrl-val" id="v-hpstr">80%</span>
          </div>
          <div class="hp-ctrl-row" style="margin-top:7px">
            <span class="hp-ctrl-lbl">耳廓头模</span>
            <div class="select-wrap" style="flex:1">
              <select class="clean-select" id="headSel" style="height:28px;font-size:11.5px;background:#fff"></select>
              <svg class="select-caret" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round">
                <polyline points="6 9 12 15 18 9"/>
              </svg>
            </div>
            <button class="mini-btn" id="openEarBtn" title="30秒盲听选出最贴合你耳朵的头模">选耳向导</button>
          </div>
        </section>

        <section class="card" style="flex:1;justify-content:space-between">
          <div>
            <div class="card-head">
              <span class="card-title">输出与音量</span>
              <span class="route-chip" id="routeChip"><i></i><span id="routeTxt">待机</span></span>
            </div>
            <div class="select-wrap">
              <select class="clean-select" id="outSel"></select>
              <svg class="select-caret" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round">
                <polyline points="6 9 12 15 18 9"/>
              </svg>
            </div>
          </div>

          <div class="vol-row">
            <button class="mute-btn" id="muteBtn" title="静音切换">
              <svg id="volIcon" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
                <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/>
                <path d="M15.54 8.46a5 5 0 0 1 0 7.07"/>
              </svg>
            </button>
            <input type="range" id="s-sysvol" min="0" max="100" value="100">
            <span class="vol-val" id="v-sysvol">100%</span>
          </div>
        </section>
      </div>

      <!-- 右栏：空间视图与实时频谱 + 听感微调 -->
      <div class="col-stack">
        <section class="card viz-card">
          <div class="card-head">
            <span class="card-title">声场与频谱</span>
            <span class="card-meta" id="stageSummary">直通</span>
          </div>

          <div class="viz-split">
            <div class="viz-well">
              <div class="viz-label-row">
                <span class="viz-label">虚拟扬声器布局</span>
                <span class="viz-badge" id="spkBadge">2.0 直通</span>
              </div>
              <div class="canvas-box">
                <canvas id="stageCanvas"></canvas>
              </div>
            </div>

            <div class="viz-well">
              <div class="viz-label-row">
                <span class="viz-label">实时频谱能量</span>
                <span class="viz-badge" id="specBadge">待机</span>
              </div>
              <div class="canvas-box">
                <canvas id="specCanvas"></canvas>
              </div>
            </div>
          </div>

          <div class="kpi-strip">
            <div class="kpi-tile">
              <div class="kpi-ico peach">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round">
                  <path d="M12 2v20M17 6v12M7 8v8M21 10v4M3 10v4"/>
                </svg>
              </div>
              <div>
                <div class="kpi-val" id="kpiLevel">-- dB</div>
                <div class="kpi-lbl">输出电平</div>
              </div>
            </div>

            <div class="kpi-tile">
              <div class="kpi-ico lavender">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round">
                  <circle cx="9" cy="12" r="5"/><circle cx="15" cy="12" r="5"/>
                </svg>
              </div>
              <div>
                <div class="kpi-val" id="kpiIC">--</div>
                <div class="kpi-lbl">耳间相关 / 居中</div>
              </div>
            </div>

            <div class="kpi-tile">
              <div class="kpi-ico mint">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round">
                  <polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>
                </svg>
              </div>
              <div>
                <div class="kpi-val" id="kpiRT">待机</div>
                <div class="kpi-lbl">引擎吞吐</div>
              </div>
            </div>
          </div>
        </section>

        <section class="card">
          <div class="card-head">
            <span class="card-title">听感微调</span>
            <button class="reset-btn" id="resetBtn" disabled>
              <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round">
                <polyline points="1 4 1 10 7 10"/><path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10"/>
              </svg>
              <span>重置</span>
            </button>
          </div>

          <div class="tune-grid">
            <div class="tune-item" id="tile-reverb">
              <div class="tune-top">
                <span class="tune-name">空间混响</span>
                <span class="tune-val" id="v-reverb">100%</span>
              </div>
              <input type="range" id="s-reverb" min="0" max="200" step="5" value="100">
            </div>

            <div class="tune-item" id="tile-width">
              <div class="tune-top">
                <span class="tune-name">声场宽度</span>
                <span class="tune-val" id="v-width">100%</span>
              </div>
              <input type="range" id="s-width" min="20" max="180" step="5" value="100">
            </div>

            <div class="tune-item" id="tile-vocal" title="BGM 模式下将居中人声定向退后推入房间反射（0%=原声，50%=默认，100%=最深退远）">
              <div class="tune-top">
                <span class="tune-name">人声退后</span>
                <span class="tune-val" id="v-vocal">50%</span>
              </div>
              <input type="range" id="s-vocal" min="0" max="100" step="5" value="50">
            </div>

            <div class="tune-item" id="tile-air">
              <div class="tune-top">
                <span class="tune-name">空气通透</span>
                <span class="tune-val" id="v-air">0.0 dB</span>
              </div>
              <input type="range" id="s-air" min="-40" max="40" step="5" value="0">
            </div>

            <div class="tune-item" id="tile-gain">
              <div class="tune-top">
                <span class="tune-name">输出增益</span>
                <span class="tune-val" id="v-gain">0.0 dB</span>
              </div>
              <input type="range" id="s-gain" min="-120" max="60" step="5" value="0">
            </div>
          </div>
        </section>
      </div>
    </div>
  </main>

  <!-- 视图 2：声学与路由 -->
  <section class="view-pane" id="view-diag">
    <div class="diag-grid">
      <div class="card">
        <div class="card-head">
          <span class="card-title">音频路由链路</span>
          <span class="card-meta" id="cableStateTxt">--</span>
        </div>

        <div class="chain-flow">
          <div class="chain-node" id="nd-sys">
            <span class="chain-step">01 源</span>
            <span class="chain-name">系统声音</span>
          </div>
          <div class="chain-node" id="nd-cab">
            <span class="chain-step">02 虚拟声卡</span>
            <span class="chain-name" id="ndCabName">未检测</span>
          </div>
          <div class="chain-node" id="nd-dsp">
            <span class="chain-step">03 引擎</span>
            <span class="chain-name" id="ndDspName">待机</span>
          </div>
          <div class="chain-node" id="nd-out">
            <span class="chain-step">04 播放</span>
            <span class="chain-name" id="ndOutName">--</span>
          </div>
        </div>

        <div class="form-row">
          <div>
            <label class="field-lbl">回环捕获端点</label>
            <div class="select-wrap">
              <select class="clean-select" id="inSel"></select>
              <svg class="select-caret" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round">
                <polyline points="6 9 12 15 18 9"/>
              </svg>
            </div>
          </div>
          <div>
            <label class="field-lbl">物理输出设备</label>
            <div class="select-wrap">
              <select class="clean-select" id="outSelDiag"></select>
              <svg class="select-caret" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round">
                <polyline points="6 9 12 15 18 9"/>
              </svg>
            </div>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <span class="card-title">实时运行遥测</span>
          <span class="card-meta" id="telRunMeta">待机</span>
        </div>

        <div class="stat-grid">
          <div class="stat-box"><b id="d-rt">--</b><span>实时倍率</span></div>
          <div class="stat-box"><b id="d-xrun">0</b><span>断流计数</span></div>
          <div class="stat-box"><b id="d-drop">0</b><span>队列丢块</span></div>
        </div>

        <div class="meter-row">
          <div class="meter-line">
            <span>L</span>
            <div class="meter-track"><div class="meter-fill" id="m-l"></div></div>
            <span id="v-ldb">-60.0 dB</span>
          </div>
          <div class="meter-line">
            <span>R</span>
            <div class="meter-track"><div class="meter-fill" id="m-r"></div></div>
            <span id="v-rdb">-60.0 dB</span>
          </div>
        </div>
      </div>
    </div>

    <div class="card" style="flex:1;min-height:0">
      <div class="card-head">
        <span class="card-title">声学引擎与实测 BRIR</span>
        <div style="display:flex;align-items:center;gap:8px">
          <span class="card-meta" id="roomTitleMeta">--</span>
          <label class="mini-btn" style="display:inline-flex;align-items:center;cursor:pointer" title="支持 HeSuVi 14ch / Impulcifer / True-Stereo 4ch / 2ch WAV">
            + 导入 BRIR WAV
            <input type="file" id="brirFileInput" accept=".wav,audio/wav" style="display:none">
          </label>
        </div>
      </div>
      <div class="brir-bar" id="brirBar"></div>
      <div id="roomBody"></div>
    </div>
  </section>

</div>

<div class="toast" id="toast"></div>

<!-- 30 秒盲选耳廓向导弹窗 -->
<div class="modal-mask" id="earModal">
  <div class="modal-box" style="max-width:500px">
    <div class="card-head" style="margin-bottom:0">
      <span class="card-title">30 秒感知选耳向导（平替耳形拍照匹配）</span>
      <button class="mini-btn" id="closeEarModal">关闭</button>
    </div>
    <div class="ear-tip">
      点击各方案「试听」播放 5 秒双耳定位音：<b>前 3 声正前方 → 中 3 声正后方 → 水平 360° 绕头</b>。<br>
      选出让你觉得“前 3 声最像在屏幕正前方、前后最分明、音色最不发闷”的一组即可。
    </div>
    <div class="ear-grid" id="earGrid"></div>
    <audio id="earAudio"></audio>
  </div>
</div>

<!-- AutoEQ 导入弹窗 -->
<div class="modal-mask" id="hpModal">
  <div class="modal-box">
    <div class="card-head" style="margin-bottom:0">
      <span class="card-title">导入 AutoEQ 耳机补偿 (支持 5000+ 型号)</span>
      <button class="mini-btn" id="closeHpModal">关闭</button>
    </div>
    <input class="modal-input" id="hpImpName" placeholder="耳机名称，例如：Sony WH-CH720N / AirPods 4">
    <input class="modal-input" id="hpImpMatch" placeholder="自动匹配设备关键词（可选，逗号分隔，如：WH-CH720,CH720）">
    <textarea class="modal-ta" id="hpImpText" placeholder="粘贴 autoeq.app 导出的 ParametricEQ.txt 内容，例如：&#10;Preamp: -6.2 dB&#10;Filter 1: ON LSC Fc 105 Hz Gain -3.2 dB Q 0.70&#10;Filter 2: ON PK Fc 2448 Hz Gain 6.9 dB Q 2.46"></textarea>
    <div class="modal-foot">
      <label class="mini-btn" style="display:inline-flex;align-items:center;cursor:pointer">
        从 .txt 读取
        <input type="file" id="hpTxtFile" accept=".txt" style="display:none">
      </label>
      <span class="modal-msg" id="hpImpMsg"></span>
      <div class="modal-actions">
        <button class="pri-btn" id="submitHpImport">保存并启用</button>
      </div>
    </div>
  </div>
</div>

<script>
const $ = s => document.querySelector(s);
const $$ = s => document.querySelectorAll(s);

let S = {};
let dead = false;
let pend = 0;
let activeView = 'console';
let draggingUntil = 0;
let optimisticUntil = 0;
let toastTimer = null;

function showToast(msg){
  const el = $('#toast');
  if (!el || !msg) return;
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 2100);
}

let smoothSpec = new Array(16).fill(0);
let smoothPulse = 0;
let stageNodes = {};
let wavePhase = 0;

const MODE_META = {
  standard: { tag: '直通对比', tint: 't-slate',
    icon: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M3 18v-6a9 9 0 0 1 18 0v6"/><path d="M21 19a2 2 0 0 1-2 2h-1a2 2 0 0 1-2-2v-3a2 2 0 0 1 2-2h3zM3 19a2 2 0 0 0 2 2h1a2 2 0 0 0 2-2v-3a2 2 0 0 0-2-2H3z"/></svg>' },
  myroom:   { tag: '近场 0.7 m', tint: 't-peach',
    icon: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><rect x="3" y="4" width="18" height="12" rx="2"/><line x1="8" y1="20" x2="16" y2="20"/><line x1="12" y1="16" x2="12" y2="20"/></svg>' },
  living:   { tag: '房间 2.0 m', tint: 't-mint',
    icon: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M4 11V7a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2v4"/><path d="M2 11h20v6a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2v-6z"/></svg>' },
  cafe:     { tag: '漫射 3.4 m', tint: 't-peach',
    icon: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M18 8h1a4 4 0 0 1 0 8h-1"/><path d="M2 8h16v9a4 4 0 0 1-4 4H6a4 4 0 0 1-4-4V8z"/></svg>' },
  cinema:   { tag: '7.1.2 影院', tint: 't-lavender',
    icon: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><rect x="2" y="4" width="20" height="16" rx="2"/><path d="M7 4v16M17 4v16M2 9h5M2 15h5M17 9h5M17 15h5"/></svg>' },
  spatial:  { tag: '360° 全息', tint: 't-lavender',
    icon: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><ellipse cx="12" cy="12" rx="9" ry="3.8"/><line x1="12" y1="3" x2="12" y2="21"/></svg>' }
};

const HP_SHORT = {
  flat: '通用直通',
  xm5: 'Sony 头戴',
  airpods: 'AirPods',
  hd600: '开放监听',
  iem: '入耳式'
};

function esc(s){
  return String(s ?? '').replace(/[&<>"']/g, c => ({
    '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'
  }[c]));
}

function shortDev(name){
  return String(name || '').replace(/ \(.*$/, '');
}

async function api(path, body){
  const r = await fetch(path, body ? {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify(body)
  } : {});
  return r.json();
}

/* 视图切换 */
$$('.view-tab').forEach(tab => {
  tab.onclick = () => {
    activeView = tab.dataset.view;
    $$('.view-tab').forEach(t => t.classList.toggle('active', t === tab));
    $$('.view-pane').forEach(p => p.classList.toggle('active', p.id === 'view-' + activeView));
    if (activeView === 'console') resizeCanvases();
  };
});

function buildModes(modes){
  const box = $('#modeGrid');
  const sig = modes.map(m => m.id).join(',');
  if (box.dataset.sig === sig) return;
  box.dataset.sig = sig;
  box.innerHTML = modes.map(m => {
    const meta = MODE_META[m.id] || {tag: m.sub || '', tint: 't-slate', icon: ''};
    return `<button class="mode-card" data-mode="${esc(m.id)}">
      <div class="mode-ico ${meta.tint}">${meta.icon}</div>
      <div class="mode-txt">
        <div class="mode-name">${esc(m.label)}</div>
        <div class="mode-sub">${esc(meta.tag)}</div>
      </div>
    </button>`;
  }).join('');
  box.querySelectorAll('.mode-card').forEach(btn => {
    btn.onclick = async () => {
      const id = btn.dataset.mode;
      S.mode = id;
      optimisticUntil = Date.now() + 700;
      renderState();
      const mObj = (S.modes || []).find(x => x.id === id);
      if (mObj) showToast(`已切换：${mObj.label}`);
      await api('/api/mode', {id});
      if (!$('#previewAudio').paused) startPreview(id);
      refresh();
    };
  });
}

function buildHp(profiles){
  const sel = $('#hpSel');
  if (!sel) return;
  const sig = profiles.map(p => p.id + ':' + p.label).join('|');
  if (sel.dataset.sig !== sig) {
    sel.dataset.sig = sig;
    const groups = {};
    const order = [];
    profiles.forEach(p => {
      const b = p.brand || '其他';
      if (!groups[b]) { groups[b] = []; order.push(b); }
      groups[b].push(p);
    });
    sel.innerHTML = order.map(b =>
      `<optgroup label="${esc(b)}">` +
      groups[b].map(p => `<option value="${esc(p.id)}">${esc(p.label)}</option>`).join('') +
      `</optgroup>`
    ).join('');
  }
  if (S.hp_profile && document.activeElement !== sel) sel.value = S.hp_profile;
  const cur = profiles.find(p => p.id === S.hp_profile);
  $('#delHpBtn').style.display = (cur && cur.custom) ? 'inline-block' : 'none';
  if (S.hp_profile === 'flat') {
    $('#hpMeta').textContent = '直通';
  } else if (S.hp_auto) {
    $('#hpMeta').textContent = '已自动匹配';
  } else {
    $('#hpMeta').textContent = cur && cur.n_bands ? `${cur.n_bands} 段 PEQ` : 'AutoEQ';
  }
}

function buildHeads(heads){
  const sel = $('#headSel');
  if (!sel) return;
  const sig = heads.map(h => h.id).join(',');
  if (sel.dataset.sig !== sig) {
    sel.dataset.sig = sig;
    sel.innerHTML = heads.map(h => `<option value="${esc(h.id)}">${esc(h.short || h.label)}</option>`).join('');
  }
  if (S.head_model && document.activeElement !== sel) sel.value = S.head_model;
}

function renderEarWizard(){
  const grid = $('#earGrid');
  if (!grid || !S.head_models) return;
  const letters = ['A', 'B', 'C', 'D'];
  grid.innerHTML = S.head_models.map((h, idx) => {
    const on = h.id === S.head_model;
    return `<div class="ear-card ${on ? 'on' : ''}">
      <div class="ear-card-head">
        <span class="ear-card-title">耳廓方案 ${letters[idx] || (idx + 1)}</span>
        <span class="ear-card-sub">${esc(h.short)}</span>
      </div>
      <div class="ear-card-sub">${esc(h.label)}</div>
      <div class="ear-card-btns">
        <button class="mini-btn" data-ear-play="${esc(h.id)}">▶ 试听 5s</button>
        <button class="pri-btn" style="height:26px;padding:0 11px;font-size:11px" data-ear-pick="${esc(h.id)}">${on ? '当前已用' : '就选这组'}</button>
      </div>
    </div>`;
  }).join('');
  const earAudio = $('#earAudio');
  grid.querySelectorAll('[data-ear-play]').forEach(btn => {
    btn.onclick = () => {
      earAudio.src = `/api/ear_test.wav?head=${encodeURIComponent(btn.dataset.earPlay)}&t=${Date.now()}`;
      earAudio.play().catch(() => {});
    };
  });
  grid.querySelectorAll('[data-ear-pick]').forEach(btn => {
    btn.onclick = async () => {
      earAudio.pause();
      await api('/api/head', {id: btn.dataset.earPick});
      $('#earModal').classList.remove('show');
      refresh();
    };
  });
}

function renderBrirBar(){
  const bar = $('#brirBar');
  if (!bar) return;
  const k = S.kernel || 'measured';
  const customs = S.custom_brirs || [];
  let html = '';
  if (S.has_measured) {
    html += `<button class="hp-pill ${k === 'measured' ? 'on' : ''}" data-bk="measured">内置实测 BRIR (KU100)</button>`;
  }
  html += `<button class="hp-pill ${k === 'synthetic' ? 'on' : ''}" data-bk="synthetic">物理合成房间 (KEMAR DB-61)</button>`;
  customs.forEach(c => {
    const ck = 'custom:' + c.id;
    html += `<span style="display:inline-flex;align-items:center;gap:4px">
      <button class="hp-pill ${k === ck ? 'on' : ''}" data-bk="${esc(ck)}">${esc(c.name)} (${esc(c.fmt)})</button>
      <button class="mini-btn danger" data-delb="${esc(c.id)}" title="删除">×</button>
    </span>`;
  });
  const sig = k + '|' + customs.map(c => c.id).join(',');
  if (bar.dataset.sig === sig) return;
  bar.dataset.sig = sig;
  bar.innerHTML = html;
  bar.querySelectorAll('[data-bk]').forEach(btn => {
    btn.onclick = async () => {
      await api('/api/kernel', {kernel: btn.dataset.bk});
      refresh();
    };
  });
  bar.querySelectorAll('[data-delb]').forEach(btn => {
    btn.onclick = async () => {
      await api('/api/delete_brir', {id: btn.dataset.delb});
      bar.dataset.sig = '';
      refresh();
    };
  });
}

function syncSelect(sel, items, current, formatter, emptyLabel){
  if (!items || !items.length) {
    if (sel.dataset.sig !== '__empty__') {
      sel.innerHTML = `<option value="">${esc(emptyLabel || '无可用设备')}</option>`;
      sel.dataset.sig = '__empty__';
    }
    sel.disabled = true;
    return;
  }
  sel.disabled = false;
  const sig = items.join('|');
  if (sel.dataset.sig !== sig) {
    sel.innerHTML = items.map(x => `<option value="${esc(x)}">${esc(formatter(x))}</option>`).join('');
    sel.dataset.sig = sig;
  }
  if (current && document.activeElement !== sel) sel.value = current;
}

function paintRange(el){
  const min = Number(el.min || 0);
  const max = Number(el.max || 100);
  const val = Number(el.value || 0);
  const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
  el.style.background = `linear-gradient(to right, #111317 0%, #111317 ${pct}%, #DFE3EC ${pct}%, #DFE3EC 100%)`;
}

function renderRoomDetails(){
  const body = $('#roomBody');
  const titleMeta = $('#roomTitleMeta');
  if (!S.room) {
    titleMeta.textContent = '直通';
    body.innerHTML = '<div class="empty-state">标准直通模式 · 未启用虚拟房间声学卷积</div>';
    return;
  }
  const rm = S.room;
  titleMeta.textContent = `${rm.title || ''} · ${rm.speakers.length} 扬声器`;
  const spkRows = rm.speakers.map((sp, i) => {
    const role = sp.el >= 25 ? '顶部高度' : (Math.abs(sp.az) <= 15 ? '中置' : (Math.abs(sp.az) <= 80 ? '前侧主声道' : '侧后环绕'));
    return `<tr>
      <td>CH ${i + 1}</td>
      <td>${role}</td>
      <td>${sp.az > 0 ? '+' + sp.az : sp.az}°</td>
      <td>${sp.el > 0 ? '+' + sp.el : sp.el}°</td>
      <td>${sp.dist.toFixed(2)} m</td>
    </tr>`;
  }).join('');

  body.innerHTML = `
    <div class="brir-src">${esc(rm.source || '')}</div>
    <div class="stat-grid" style="grid-template-columns:repeat(5,1fr);margin-bottom:12px">
      <div class="stat-box"><b>${rm.w}×${rm.d}×${rm.h}</b><span>房间尺寸 (m)</span></div>
      <div class="stat-box"><b>${rm.vol} m³</b><span>空间容积</span></div>
      <div class="stat-box"><b>${rm.rt60} s</b><span>混响 RT60</span></div>
      <div class="stat-box"><b>${rm.drr > 0 ? '+' + rm.drr : rm.drr} dB</b><span>直达混响比</span></div>
      <div class="stat-box"><b>${rm.fs} Hz</b><span>Schroeder 频点</span></div>
    </div>
    <table class="spk-table">
      <thead><tr><th>通道</th><th>声场位置</th><th>方位角 Az</th><th>仰角 El</th><th>距离 Dist</th></tr></thead>
      <tbody>${spkRows}</tbody>
    </table>`;
}

function renderState(){
  if (!S.modes) return;
  if (S.version) $('#verPill').textContent = 'v' + S.version;

  buildModes(S.modes);
  if (S.hp_profiles) buildHp(S.hp_profiles);
  if (S.head_models) buildHeads(S.head_models);
  renderBrirBar();

  $$('.mode-card').forEach(el => el.classList.toggle('on', el.dataset.mode === S.mode));
  const curK = S.kernel || 'measured';
  $$('#kernelSwitch .seg-btn').forEach(btn => {
    btn.classList.toggle('on', btn.dataset.k === curK || (btn.dataset.k === 'measured' && curK.startsWith('custom:')));
  });

  if (Date.now() > draggingUntil && S.hp_strength !== undefined) {
    const hs = Math.round(S.hp_strength * 100);
    $('#s-hpstr').value = hs;
    paintRange($('#s-hpstr'));
    $('#v-hpstr').textContent = hs + '%';
  }

  const curMode = S.modes.find(m => m.id === S.mode);
  const modeLabel = curMode ? curMode.label : S.mode;
  if (S.room) {
    const kTag = curK === 'synthetic' ? '合成' : (curK.startsWith('custom:') ? '自定义实测' : '实测 KU100');
    $('#stageSummary').textContent = `${modeLabel} · ${kTag} · RT60 ${S.room.rt60}s`;
    $('#spkBadge').textContent = `${S.room.speakers.length} 声道声场`;
  } else {
    $('#stageSummary').textContent = `${modeLabel} · 直通`;
    $('#spkBadge').textContent = '2.0 直通';
  }

  // 主电源按钮
  const busy = S.busy || pend > 0;
  const pb = $('#powerBtn');
  pb.classList.toggle('on', !!S.running);
  pb.disabled = dead || busy;
  $('#powerTxt').textContent = busy ? '切换中…' : (S.running ? '运行中' : '开启音效');

  // 接管状态
  const rc = $('#routeChip');
  rc.classList.toggle('routed', !!S.routed);
  $('#routeTxt').textContent = S.routed ? '已接管' : '待机';

  // 设备下拉
  syncSelect($('#outSel'), S.outs, S.out, shortDev, '未检测到输出设备');
  syncSelect($('#outSelDiag'), S.outs, S.out, shortDev, '未检测到输出设备');
  syncSelect($('#inSel'), S.ins, S['in'], x => x, '未检测到虚拟声卡回环');

  // 音量与静音
  const volPct = S.sys_vol !== undefined ? Math.round(S.sys_vol * 100) : 100;
  const muted = !!S.sys_mute;
  $('#muteBtn').classList.toggle('muted', muted);
  $('#volIcon').innerHTML = muted
    ? '<polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><line x1="23" y1="9" x2="17" y2="15"/><line x1="17" y1="9" x2="23" y2="15"/>'
    : '<polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/>';

  if (Date.now() > draggingUntil) {
    $('#s-sysvol').value = volPct;
    paintRange($('#s-sysvol'));
    $('#v-sysvol').textContent = muted ? '静音' : (volPct + '%');
  }

  // 五维微调
  if (S.custom && Date.now() > draggingUntil) {
    const rev = Math.round(S.custom.reverb * 100);
    const wid = Math.round(S.custom.width * 100);
    const voc = Math.round((S.custom.vocal_recess ?? 0.5) * 100);
    const air10 = Math.round(S.custom.air * 10);
    const gain10 = Math.round((S.custom.gain_db || 0) * 10);

    $('#s-reverb').value = rev;
    $('#s-width').value = wid;
    $('#s-vocal').value = voc;
    $('#s-air').value = air10;
    $('#s-gain').value = gain10;
    ['s-reverb', 's-width', 's-vocal', 's-air', 's-gain'].forEach(id => paintRange($('#' + id)));

    updateTuneLabels(rev, wid, voc, air10, gain10);
  }

  // 遥测指标
  const tel = S.telemetry || {};
  if (S.running) {
    const peakDb = Math.max(tel.l_db ?? -60, tel.r_db ?? -60);
    $('#kpiLevel').textContent = peakDb <= -59 ? '静音' : `${peakDb.toFixed(1)} dB`;
    if (S.mode === 'cinema' || S.mode === 'spatial') {
      $('#kpiIC').textContent = `IC ${(tel.ic ?? 1).toFixed(2)} · 居中 ${Math.round((tel.k ?? 0) * 100)}%`;
    } else {
      $('#kpiIC').textContent = `IC ${(tel.ic ?? 1).toFixed(2)}`;
    }
    $('#kpiRT').textContent = S.rt > 0 ? `${S.rt.toFixed(1)}× RT` : '运行中';
    $('#specBadge').textContent = peakDb > -50 ? '活跃' : '无信号';
  } else {
    $('#kpiLevel').textContent = '-- dB';
    $('#kpiIC').textContent = '--';
    $('#kpiRT').textContent = '待机';
    $('#specBadge').textContent = '待机';
  }

  // 诊断视图更新
  $('#cableStateTxt').textContent = S.cable ? `已就绪 · ${shortDev(S.cable)}` : '未检测到虚拟声卡';
  $('#ndCabName').textContent = S.cable ? shortDev(S.cable) : '未安装';
  $('#ndDspName').textContent = S.running ? (curMode ? curMode.label : '运行中') : '待机';
  $('#ndOutName').textContent = S.out ? shortDev(S.out) : '--';

  $('#nd-sys').className = 'chain-node ' + (S.routed ? 'ok' : '');
  $('#nd-cab').className = 'chain-node ' + (S.cable ? (S.routed ? 'ok' : '') : '');
  $('#nd-dsp').className = 'chain-node ' + (S.running ? 'active' : '');
  $('#nd-out').className = 'chain-node ' + (S.out && S.running ? 'ok' : '');

  $('#telRunMeta').textContent = S.running ? '实时监测中' : '待机';
  $('#d-rt').textContent = S.running && S.rt > 0 ? `${S.rt.toFixed(1)}×` : '--';
  $('#d-xrun').textContent = String(S.xrun ?? 0);
  $('#d-drop').textContent = String(S.dropped ?? 0);

  const ldb = S.running ? (tel.l_db ?? -60) : -60;
  const rdb = S.running ? (tel.r_db ?? -60) : -60;
  $('#v-ldb').textContent = `${ldb.toFixed(1)} dB`;
  $('#v-rdb').textContent = `${rdb.toFixed(1)} dB`;
  $('#m-l').style.width = `${Math.max(0, Math.min(100, ((ldb + 60) / 60) * 100))}%`;
  $('#m-r').style.width = `${Math.max(0, Math.min(100, ((rdb + 60) / 60) * 100))}%`;

  renderRoomDetails();

  // 异常与驱动缺失提示条（无废话，直接给状态与修复入口）
  const bar = $('#alertBar');
  const vbBtn = $('#installVbBtn');
  if (S.error) {
    bar.className = 'alert-bar show err';
    $('#alertTxt').textContent = S.error;
    vbBtn.style.display = S.cable ? 'none' : 'inline-block';
  } else if (!S.cable) {
    bar.className = 'alert-bar show warn';
    $('#alertTxt').textContent = '未检测到虚拟声卡驱动';
    vbBtn.style.display = 'inline-block';
  } else if (S.warn) {
    bar.className = 'alert-bar show warn';
    $('#alertTxt').textContent = S.warn;
    vbBtn.style.display = 'none';
  } else {
    bar.className = 'alert-bar';
    vbBtn.style.display = 'none';
  }
}

function updateTuneLabels(rev, wid, voc, air10, gain10){
  $('#v-reverb').textContent = rev + '%';
  $('#v-width').textContent = wid + '%';
  $('#v-vocal').textContent = voc + '%';
  $('#v-air').textContent = (air10 > 0 ? '+' : '') + (air10 / 10).toFixed(1) + ' dB';
  $('#v-gain').textContent = (gain10 > 0 ? '+' : '') + (gain10 / 10).toFixed(1) + ' dB';

  $('#tile-reverb').classList.toggle('modified', rev !== 100);
  $('#tile-width').classList.toggle('modified', wid !== 100);
  $('#tile-vocal').classList.toggle('modified', voc !== 50);
  $('#tile-air').classList.toggle('modified', air10 !== 0);
  $('#tile-gain').classList.toggle('modified', gain10 !== 0);
  $('#resetBtn').disabled = (rev === 100 && wid === 100 && voc === 50 && air10 === 0 && gain10 === 0);
}

/* HiDPI Canvas 尺寸同步 */
function syncCanvasDpr(cv){
  const rect = cv.getBoundingClientRect();
  if (!rect.width || !rect.height) return null;
  const dpr = window.devicePixelRatio || 1;
  const w = Math.round(rect.width * dpr);
  const h = Math.round(rect.height * dpr);
  if (cv.width !== w || cv.height !== h) {
    cv.width = w;
    cv.height = h;
  }
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return {ctx, w: rect.width, h: rect.height};
}

function resizeCanvases(){
  syncCanvasDpr($('#stageCanvas'));
  syncCanvasDpr($('#specCanvas'));
}
window.addEventListener('resize', resizeCanvases);

/* 绘制 2D 虚拟扬声器声场图 */
function drawStage(){
  const info = syncCanvasDpr($('#stageCanvas'));
  if (!info) return;
  const {ctx, w, h} = info;
  ctx.clearRect(0, 0, w, h);

  const cx = w * 0.5;
  const cy = h * 0.53;
  const maxR = Math.min(w, h) * 0.40;
  const widthMul = S.custom ? (S.custom.width || 1.0) : 1.0;

  // 同心声场参照环
  [0.42, 0.72, 1.0].forEach((f, idx) => {
    ctx.beginPath();
    ctx.arc(cx, cy, maxR * f, 0, Math.PI * 2);
    ctx.strokeStyle = idx === 2 ? '#DCE0E8' : '#E5E8EF';
    ctx.lineWidth = 1;
    if (idx < 2) ctx.setLineDash([3, 4]);
    else ctx.setLineDash([]);
    ctx.stroke();
  });
  ctx.setLineDash([]);

  // 正前方方位标识
  ctx.fillStyle = '#9CA4B2';
  ctx.font = '700 9.5px -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'bottom';
  ctx.fillText('前', cx, cy - maxR - 4);

  // 实时音频脉冲波纹（仅在真实运行且有信号时）
  const liveLevel = S.running ? (S.level || 0) : 0;
  smoothPulse += (liveLevel - smoothPulse) * 0.22;
  if (S.running && smoothPulse > 0.015) {
    const rPulse = maxR * (0.28 + Math.min(0.68, smoothPulse * 1.1));
    ctx.beginPath();
    ctx.arc(cx, cy, rPulse, 0, Math.PI * 2);
    ctx.strokeStyle = `rgba(17,19,23,${Math.min(0.24, smoothPulse * 0.4).toFixed(3)})`;
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  // 中心听者标识
  ctx.beginPath();
  ctx.arc(cx, cy, 10, 0, Math.PI * 2);
  ctx.fillStyle = '#111317';
  ctx.fill();
  // 朝向指示三角（正前方）
  ctx.beginPath();
  ctx.moveTo(cx, cy - 15);
  ctx.lineTo(cx - 4.5, cy - 9);
  ctx.lineTo(cx + 4.5, cy - 9);
  ctx.closePath();
  ctx.fillStyle = '#111317';
  ctx.fill();

  const rm = S.room;
  if (!rm || !rm.speakers || !rm.speakers.length) {
    // 直通模式：仅耳侧 L / R 两点
    const pts = [{az: -90, lbl: 'L'}, {az: 90, lbl: 'R'}];
    pts.forEach(p => {
      const x = cx + (p.az < 0 ? -maxR * 0.45 : maxR * 0.45);
      const y = cy;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(x, y);
      ctx.strokeStyle = '#CFD5E0';
      ctx.lineWidth = 1.5;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(x, y, 12, 0, Math.PI * 2);
      ctx.fillStyle = '#FFFFFF';
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = '#111317';
      ctx.stroke();

      ctx.fillStyle = '#111317';
      ctx.font = '700 10px -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(p.lbl, x, y + 0.5);
    });
    return;
  }

  const maxDist = Math.max(...rm.speakers.map(s => s.dist), 1.0);
  const telDb = (S.running && S.telemetry) ? Math.max(S.telemetry.l_db ?? -60, S.telemetry.r_db ?? -60) : -60;
  const activeEnergy = S.running ? Math.max(0, Math.min(1, (telDb + 52) / 36)) : 0;
  wavePhase = (wavePhase + 0.018 + activeEnergy * 0.024) % 1;

  // 轻声波涟漪（有真实音频播放时，柔和提示声场活跃状态）
  if (activeEnergy > 0.08) {
    for (let k = 0; k < 2; k++) {
      const ph = (wavePhase + k * 0.5) % 1;
      const rr = maxR * (0.18 + 0.80 * ph);
      const alpha = (1 - ph) * 0.14 * activeEnergy;
      ctx.beginPath();
      ctx.arc(cx, cy, rr, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(18,183,106,${alpha.toFixed(3)})`;
      ctx.lineWidth = 1.4;
      ctx.stroke();
    }
  }

  const seenKeys = new Set();
  rm.speakers.forEach((sp, idx) => {
    const azAdj = Math.max(-175, Math.min(175, sp.az * (0.75 + 0.25 * widthMul)));
    const rad = (azAdj - 90) * Math.PI / 180;
    const normD = 0.44 + 0.52 * (sp.dist / maxDist);
    const r = maxR * normD;
    const tx = cx + Math.cos(rad) * r;
    const ty = cy + Math.sin(rad) * r;
    const key = 's' + idx;
    seenKeys.add(key);
    if (!stageNodes[key]) {
      stageNodes[key] = {x: tx, y: ty, a: 0.2};
    } else {
      // 平滑阻尼插值：切换模式或拖动声场宽度时扬声器丝滑移动而非硬跳
      stageNodes[key].x += (tx - stageNodes[key].x) * 0.20;
      stageNodes[key].y += (ty - stageNodes[key].y) * 0.20;
      stageNodes[key].a += (1 - stageNodes[key].a) * 0.18;
    }
    const x = stageNodes[key].x;
    const y = stageNodes[key].y;
    const alpha = stageNodes[key].a;
    const isTop = sp.el >= 25;
    const isCenter = Math.abs(sp.az) < 5;

    ctx.save();
    ctx.globalAlpha = alpha;
    // 声波连接线
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(x, y);
    ctx.strokeStyle = S.running ? 'rgba(17,19,23,0.18)' : 'rgba(17,19,23,0.08)';
    ctx.lineWidth = isCenter ? 2 : 1.2;
    if (isTop) ctx.setLineDash([3, 3]);
    else ctx.setLineDash([]);
    ctx.stroke();
    ctx.setLineDash([]);

    // 扬声器节点
    if (isTop) {
      ctx.beginPath();
      ctx.arc(x, y, 8.5, 0, Math.PI * 2);
      ctx.strokeStyle = '#111317';
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.arc(x, y, isCenter ? 6.5 : 5, 0, Math.PI * 2);
    ctx.fillStyle = isCenter ? '#12B76A' : '#111317';
    ctx.fill();
    ctx.restore();
  });
  Object.keys(stageNodes).forEach(k => { if (!seenKeys.has(k)) delete stageNodes[k]; });
}

/* 绘制 16 段平滑频谱曲线（极简深色样条 + 顶部黑底峰值胶囊） */
function drawSpectrum(){
  const info = syncCanvasDpr($('#specCanvas'));
  if (!info) return;
  const {ctx, w, h} = info;
  ctx.clearRect(0, 0, w, h);

  const spec = (S.running && S.telemetry && S.telemetry.spectrum) ? S.telemetry.spectrum : null;
  const n = 16;
  let maxIdx = 0, maxVal = -1;

  for (let i = 0; i < n; i++) {
    const target = spec ? spec[i] : 0.0;
    const alpha = target > smoothSpec[i] ? 0.36 : 0.16;
    smoothSpec[i] += (target - smoothSpec[i]) * alpha;
    if (smoothSpec[i] > maxVal) {
      maxVal = smoothSpec[i];
      maxIdx = i;
    }
  }

  const padL = 10, padR = 10, padT = 24, padB = 22;
  const uw = w - padL - padR;
  const uh = h - padT - padB;
  const baseY = h - padB;

  // 轻参考基准线
  ctx.beginPath();
  ctx.moveTo(padL, baseY);
  ctx.lineTo(w - padR, baseY);
  ctx.strokeStyle = '#DFE3EC';
  ctx.lineWidth = 1;
  ctx.stroke();

  const pts = [];
  for (let i = 0; i < n; i++) {
    const x = padL + (i / (n - 1)) * uw;
    const y = baseY - Math.max(0.02, smoothSpec[i]) * uh;
    pts.push({x, y});
  }

  // 面积柔光填充
  const grad = ctx.createLinearGradient(0, padT, 0, baseY);
  grad.addColorStop(0, S.running ? 'rgba(17,19,23,0.14)' : 'rgba(17,19,23,0.04)');
  grad.addColorStop(1, 'rgba(17,19,23,0.00)');

  ctx.beginPath();
  ctx.moveTo(pts[0].x, baseY);
  ctx.lineTo(pts[0].x, pts[0].y);
  for (let i = 0; i < pts.length - 1; i++) {
    const mx = (pts[i].x + pts[i + 1].x) * 0.5;
    const my = (pts[i].y + pts[i + 1].y) * 0.5;
    ctx.quadraticCurveTo(pts[i].x, pts[i].y, mx, my);
  }
  ctx.lineTo(pts[n - 1].x, pts[n - 1].y);
  ctx.lineTo(pts[n - 1].x, baseY);
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();

  // 主平滑曲线
  ctx.beginPath();
  ctx.moveTo(pts[0].x, pts[0].y);
  for (let i = 0; i < pts.length - 1; i++) {
    const mx = (pts[i].x + pts[i + 1].x) * 0.5;
    const my = (pts[i].y + pts[i + 1].y) * 0.5;
    ctx.quadraticCurveTo(pts[i].x, pts[i].y, mx, my);
  }
  ctx.lineTo(pts[n - 1].x, pts[n - 1].y);
  ctx.strokeStyle = S.running ? '#111317' : '#B8C0CE';
  ctx.lineWidth = 2.2;
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  ctx.stroke();

  // 峰值节点与曜石黑胶囊标注（仅当有真实信号时）
  const bands = ['50', '75', '110', '160', '230', '340', '500', '750', '1.1k', '1.6k', '2.4k', '3.5k', '5.2k', '7.6k', '11k', '16k'];
  if (S.running && maxVal > 0.08) {
    const pk = pts[maxIdx];
    ctx.beginPath();
    ctx.arc(pk.x, pk.y, 4.5, 0, Math.PI * 2);
    ctx.fillStyle = '#111317';
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#FFFFFF';
    ctx.stroke();

    const tag = bands[maxIdx] + ' Hz';
    ctx.font = '700 10.5px -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif';
    const tw = ctx.measureText(tag).width + 14;
    const tx = Math.max(padL, Math.min(w - padR - tw, pk.x - tw / 2));
    const ty = Math.max(2, pk.y - 24);
    ctx.fillStyle = '#111317';
    ctx.beginPath();
    ctx.roundRect(tx, ty, tw, 18, 9);
    ctx.fill();
    ctx.fillStyle = '#FFFFFF';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(tag, tx + tw / 2, ty + 9.5);
  }

  // 底部频率刻度
  ctx.fillStyle = '#8C94A2';
  ctx.font = '600 10px -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif';
  ctx.textBaseline = 'top';
  [0, 5, 10, 15].forEach(i => {
    ctx.textAlign = i === 0 ? 'left' : (i === 15 ? 'right' : 'center');
    ctx.fillText(bands[i], pts[i].x, baseY + 6);
  });
}

function anim(){
  if (activeView === 'console') {
    drawStage();
    drawSpectrum();
  }
  requestAnimationFrame(anim);
}

async function refresh(){
  try {
    const next = await api('/api/state');
    if (Date.now() < optimisticUntil && S.mode) {
      next.mode = S.mode;
    }
    S = next;
    dead = false;
    renderState();
  } catch(e) {
    dead = true;
  }
}

/* 零动画快捷键（1–6 秒切模式，Esc 关闭弹窗） */
document.addEventListener('keydown', e => {
  if (e.key === 'Escape') {
    $('#hpModal').classList.remove('show');
    $('#earAudio').pause();
    $('#earModal').classList.remove('show');
    return;
  }
  const tag = (e.target && e.target.tagName || '').toUpperCase();
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
  const idx = Number(e.key) - 1;
  if (idx >= 0 && idx < 6 && S.modes && S.modes[idx]) {
    const m = S.modes[idx];
    S.mode = m.id;
    optimisticUntil = Date.now() + 700;
    renderState();
    showToast(`已切换：${m.label}`);
    api('/api/mode', {id: m.id}).then(() => refresh());
  }
});

/* 交互绑定 */
$('#powerBtn').onclick = async () => {
  pend++;
  renderState();
  try { await api('/api/toggle'); } finally { pend--; refresh(); }
};

async function changeDevice(payload){
  pend++;
  renderState();
  try { await api('/api/dev', payload); } finally { pend--; refresh(); }
}

$('#outSel').onchange = e => changeDevice({out: e.target.value});
$('#outSelDiag').onchange = e => changeDevice({out: e.target.value});
$('#inSel').onchange = e => changeDevice({'in': e.target.value});

/* v5.0 内核切换 + 耳机 AutoEQ 选择/强度/导入 + BRIR WAV 导入 */
$$('#kernelSwitch .seg-btn').forEach(btn => {
  btn.onclick = async () => {
    const k = btn.dataset.k;
    showToast(k === 'measured' ? '声学内核：实测房间 BRIR' : '声学内核：物理合成房间');
    await api('/api/kernel', {kernel: k});
    if (!$('#previewAudio').paused) startPreview(S.mode);
    refresh();
  };
});

$('#hpSel').onchange = async e => {
  const id = e.target.value;
  S.hp_profile = id;
  const lbl = e.target.options[e.target.selectedIndex]?.textContent || id;
  showToast(`耳机补偿：${lbl}`);
  await api('/api/hp', {id});
  if (!$('#previewAudio').paused) startPreview(S.mode);
  refresh();
};

let hpStrTimer = null;
$('#s-hpstr').addEventListener('pointerdown', () => { draggingUntil = Date.now() + 800; });
$('#s-hpstr').addEventListener('input', e => {
  draggingUntil = Date.now() + 800;
  paintRange(e.target);
  const v = Number(e.target.value);
  $('#v-hpstr').textContent = v + '%';
  clearTimeout(hpStrTimer);
  hpStrTimer = setTimeout(() => api('/api/hp', {strength: v / 100}), 45);
});

$('#openImportHpBtn').onclick = () => {
  $('#hpImpMsg').textContent = '';
  $('#hpModal').classList.add('show');
};
$('#closeHpModal').onclick = () => $('#hpModal').classList.remove('show');
$('#hpModal').onclick = e => { if (e.target === $('#hpModal')) $('#hpModal').classList.remove('show'); };
$('#hpTxtFile').onchange = e => {
  const f = e.target.files && e.target.files[0];
  if (!f) return;
  if (!$('#hpImpName').value.trim()) {
    $('#hpImpName').value = f.name.replace(/\s*ParametricEQ\.txt$/i, '').replace(/\.txt$/i, '');
  }
  const rd = new FileReader();
  rd.onload = () => { $('#hpImpText').value = rd.result || ''; };
  rd.readAsText(f);
  e.target.value = '';
};
$('#submitHpImport').onclick = async () => {
  const name = $('#hpImpName').value.trim();
  const text = $('#hpImpText').value.trim();
  const match = $('#hpImpMatch').value.trim();
  const r = await api('/api/import_hp', {name, text, match});
  if (r.ok) {
    $('#hpModal').classList.remove('show');
    $('#hpImpName').value = '';
    $('#hpImpMatch').value = '';
    $('#hpImpText').value = '';
    $('#hpSel').dataset.sig = '';
    refresh();
  } else {
    $('#hpImpMsg').textContent = r.msg || '导入失败';
  }
};
$('#delHpBtn').onclick = async () => {
  if (!S.hp_profile) return;
  await api('/api/delete_hp', {id: S.hp_profile});
  $('#hpSel').dataset.sig = '';
  refresh();
};

$('#brirFileInput').onchange = async e => {
  const f = e.target.files && e.target.files[0];
  if (!f) return;
  const rd = new FileReader();
  rd.onload = async () => {
    const b64 = String(rd.result || '').split(',')[1] || '';
    const r = await api('/api/import_brir', {name: f.name, data: b64});
    if (!r.ok && r.msg) {
      $('#alertBar').className = 'alert-bar show err';
      $('#alertTxt').textContent = r.msg;
    }
    $('#brirBar').dataset.sig = '';
    refresh();
  };
  rd.readAsDataURL(f);
  e.target.value = '';
};

let volTimer = null;
$('#s-sysvol').addEventListener('pointerdown', () => { draggingUntil = Date.now() + 800; });
$('#s-sysvol').addEventListener('input', e => {
  draggingUntil = Date.now() + 800;
  paintRange(e.target);
  const v = Number(e.target.value);
  $('#v-sysvol').textContent = v + '%';
  clearTimeout(volTimer);
  volTimer = setTimeout(() => api('/api/volume', {vol: v / 100, mute: false}), 35);
});

$('#muteBtn').onclick = async () => {
  await api('/api/volume', {mute: !S.sys_mute});
  refresh();
};

$('#installVbBtn').onclick = async () => {
  const btn = $('#installVbBtn');
  btn.textContent = '安装中…';
  btn.disabled = true;
  try {
    const r = await api('/api/install_vbcable', {});
    if (!r.ok && r.msg) $('#alertTxt').textContent = r.msg;
  } finally {
    btn.textContent = '安装虚拟声卡';
    btn.disabled = false;
    refresh();
  }
};

$('#headSel').onchange = async e => {
  await api('/api/head', {id: e.target.value});
  if (!$('#previewAudio').paused) startPreview(S.mode);
  refresh();
};
$('#openEarBtn').onclick = () => {
  renderEarWizard();
  $('#earModal').classList.add('show');
};
$('#closeEarModal').onclick = () => {
  $('#earAudio').pause();
  $('#earModal').classList.remove('show');
};
$('#earModal').onclick = e => {
  if (e.target === $('#earModal')) {
    $('#earAudio').pause();
    $('#earModal').classList.remove('show');
  }
};

let tuneTimer = null;
function pushTune(){
  draggingUntil = Date.now() + 800;
  const rev = Number($('#s-reverb').value);
  const wid = Number($('#s-width').value);
  const voc = Number($('#s-vocal').value);
  const air10 = Number($('#s-air').value);
  const gain10 = Number($('#s-gain').value);
  updateTuneLabels(rev, wid, voc, air10, gain10);
  clearTimeout(tuneTimer);
  tuneTimer = setTimeout(() => api('/api/custom', {
    reverb: rev / 100,
    width: wid / 100,
    vocal_recess: voc / 100,
    air: air10 / 10,
    gain_db: gain10 / 10
  }), 40);
}
['reverb', 'width', 'vocal', 'air', 'gain'].forEach(k => {
  const el = $('#s-' + k);
  el.addEventListener('pointerdown', () => { draggingUntil = Date.now() + 800; });
  el.addEventListener('input', e => { paintRange(e.target); pushTune(); });
});

$('#resetBtn').onclick = async () => {
  await api('/api/custom', {reset: true});
  refresh();
};

/* 试听控制 */
const prevBtn = $('#previewBtn');
const prevAudio = $('#previewAudio');
function setPreviewUI(on){
  prevBtn.classList.toggle('playing', on);
  $('#prevTxt').textContent = on ? '停止' : '试听';
  $('#prevIcon').innerHTML = on
    ? '<rect x="5" y="5" width="14" height="14" rx="2"/>'
    : '<polygon points="6,4 20,12 6,20"/>';
}
function startPreview(mode){
  setPreviewUI(true);
  prevAudio.src = `/api/preview.wav?mode=${encodeURIComponent(mode || S.mode || 'cafe')}&t=${Date.now()}`;
  prevAudio.play().catch(() => setPreviewUI(false));
}
prevBtn.onclick = () => {
  if (!prevAudio.paused) {
    prevAudio.pause();
    prevAudio.currentTime = 0;
    setPreviewUI(false);
    return;
  }
  startPreview(S.mode);
};
prevAudio.onended = () => setPreviewUI(false);
prevAudio.onerror = () => setPreviewUI(false);

resizeCanvases();
refresh();
requestAnimationFrame(anim);
setInterval(() => { if (!pend) refresh(); }, 260);
</script>
</body>
</html>
"""


def make_handler(state):
    """state 需提供 snapshot() / set_mode() / set_dev() / set_hp() / set_custom() / set_volume() / install_vbcable() / toggle() / shutdown()。"""

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype='application/json'):
            data = body if isinstance(body, bytes) else body.encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', ctype + '; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            try:
                self.wfile.write(data)
            except Exception:
                pass

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            p = u.path
            if p in ('/', '/index.html'):
                self._send(200, PAGE, 'text/html')
            elif p == '/api/state':
                try:
                    body = json.dumps(state.snapshot(), ensure_ascii=False)
                except Exception as e:
                    body = json.dumps({'error': str(e)})
                self._send(200, body)
            elif p == '/api/preview.wav' and hasattr(state, 'render_preview'):
                qs = urllib.parse.parse_qs(u.query)
                m = (qs.get('mode') or ['cafe'])[0]
                wav = state.render_preview(m)
                self._send(200, wav, 'audio/wav')
            elif p == '/api/ear_test.wav' and hasattr(state, 'render_ear_test'):
                qs = urllib.parse.parse_qs(u.query)
                h = (qs.get('head') or ['ku100'])[0]
                wav = state.render_ear_test(h)
                if wav:
                    self._send(200, wav, 'audio/wav')
                else:
                    self._send(404, '{"error":"ear_test asset missing"}')
            elif p == '/favicon.ico':
                self._send(204, b'')
            else:
                self._send(404, '{"error":"not found"}')

        def do_POST(self):
            p = urllib.parse.urlparse(self.path).path
            n = int(self.headers.get('Content-Length') or 0)
            try:
                body = json.loads(self.rfile.read(n) or b'{}')
            except Exception:
                body = {}

            if p == '/api/mode':
                state.set_mode(body.get('id', ''))
            elif p == '/api/dev':
                state.set_dev(body.get('in'), body.get('out'))
            elif p == '/api/hp':
                if hasattr(state, 'set_hp'):
                    state.set_hp(body.get('id'), body.get('strength'))
            elif p == '/api/import_hp':
                if hasattr(state, 'import_hp'):
                    ok, msg, pid = state.import_hp(body.get('name', ''), body.get('text', ''), body.get('match', ''))
                    self._send(200, json.dumps({'ok': ok, 'msg': msg, 'id': pid}, ensure_ascii=False))
                    return
            elif p == '/api/delete_hp':
                if hasattr(state, 'delete_hp'):
                    ok = state.delete_hp(body.get('id', ''))
                    self._send(200, json.dumps({'ok': ok}, ensure_ascii=False))
                    return
            elif p == '/api/kernel':
                if hasattr(state, 'set_kernel'):
                    state.set_kernel(body.get('kernel', 'measured'))
            elif p == '/api/head':
                if hasattr(state, 'set_head'):
                    state.set_head(body.get('id', 'ku100'))
            elif p == '/api/import_brir':
                if hasattr(state, 'import_brir'):
                    ok, msg, info = state.import_brir(body.get('name', ''), body.get('data', ''))
                    self._send(200, json.dumps({'ok': ok, 'msg': msg, 'info': info}, ensure_ascii=False))
                    return
            elif p == '/api/delete_brir':
                if hasattr(state, 'delete_brir'):
                    ok = state.delete_brir(body.get('id', ''))
                    self._send(200, json.dumps({'ok': ok}, ensure_ascii=False))
                    return
            elif p == '/api/custom':
                if hasattr(state, 'set_custom'):
                    state.set_custom(body)
            elif p == '/api/volume':
                if hasattr(state, 'set_volume'):
                    state.set_volume(body.get('vol'), body.get('mute'))
            elif p == '/api/install_vbcable':
                if hasattr(state, 'install_vbcable'):
                    ok, msg = state.install_vbcable()
                    self._send(200, json.dumps({'ok': ok, 'msg': msg}, ensure_ascii=False))
                    return
            elif p == '/api/toggle':
                state.toggle()
            elif p == '/api/show':
                if hasattr(state, 'show_window'):
                    state.show_window()
            elif p == '/api/quit':
                self._send(200, '{"ok":true}')
                threading.Thread(target=state.shutdown, daemon=True).start()
                return
            else:
                self._send(404, '{"error":"not found"}')
                return
            self._send(200, '{"ok":true}')

    return H


def serve(state, port=8637):
    httpd = ThreadingHTTPServer(('127.0.0.1', port), make_handler(state))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd
