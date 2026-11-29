import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import japanize_matplotlib
import unicodedata
import math
import os
import io
import base64
import requests
import html
from PIL import Image

# -------------------------
# 0. 画像ヘルパー（縮小＋キャッシュで軽量化）＆ページ設定
# -------------------------
@st.cache_data(show_spinner=False)
def find_image_path(stem):
    """拡張子の大文字・小文字やサブフォルダ(assets/images)にも対応して画像を検索"""
    target = stem.lower()
    valid_exts = (".png", ".jpg", ".jpeg", ".webp")
    search_dirs = [".", "assets", "images"]
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for fname in os.listdir(d):
            base, ext = os.path.splitext(fname)
            if base.lower() == target and ext.lower() in valid_exts:
                return os.path.join(d, fname)
    return None

@st.cache_data(show_spinner=False)
def get_optimized_image_base64(path, max_size=140):
    """画像を縮小圧縮してBase64キャッシュ（拡張子と実形式の不一致も自動補正）"""
    if not path or not os.path.exists(path):
        return None
    try:
        with Image.open(path) as im:
            im.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                im.save(buf, format="PNG", optimize=True)
                mime = "png"
            else:
                im.convert("RGB").save(buf, format="JPEG", quality=85, optimize=True)
                mime = "jpeg"
            encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
            return f"data:image/{mime};base64,{encoded}"
    except Exception:
        with open(path, "rb") as f:
            raw = f.read()
        if raw.startswith(b"\xff\xd8\xff"):
            mime = "jpeg"
        elif raw.startswith(b"\x89PNG"):
            mime = "png"
        elif raw.startswith(b"RIFF") and b"WEBP" in raw[:16]:
            mime = "webp"
        else:
            ext = os.path.splitext(path)[1].lower().lstrip(".")
            mime = "jpeg" if ext in ("jpg", "jpeg") else ext
        encoded = base64.b64encode(raw).decode("utf-8")
        return f"data:image/{mime};base64,{encoded}"

ICON_PATH = find_image_path("cat_icon")
MASCOT_PATH = find_image_path("cat_mascot")

page_icon_val = ICON_PATH if ICON_PATH else "🐾"
st.set_page_config(
    page_title="ジェルネイル成分リスク評価シミュレーター",
    page_icon=page_icon_val,
    layout="wide"
)

icon_b64 = get_optimized_image_base64(ICON_PATH, max_size=140)
mascot_b64 = get_optimized_image_base64(MASCOT_PATH, max_size=140)

# -------------------------
# デザインCSS（案内猫＋ハイエンド調和デザイン）
# -------------------------
st.markdown("""
<style>
.stApp {
    background-color: #FAF8F5;
    font-family: 'Helvetica Neue', 'Yu Gothic', 'YuGothic', 'Hiragino Kaku Gothic ProN', sans-serif;
}

/* サイドバー */
section[data-testid="stSidebar"] {
    background-color: #262422;
    color: #F3EFEA;
}
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span {
    color: #F3EFEA;
}
section[data-testid="stSidebar"] input {
    background-color: #383430 !important;
    color: #FFFFFF !important;
    border: 1px solid #57514B !important;
    border-radius: 10px !important;
}
section[data-testid="stSidebar"] input::placeholder {
    color: #B5ACA4 !important;
    opacity: 1 !important;
}
section[data-testid="stSidebar"] [data-testid="stExpander"] {
    background-color: #302D2A !important;
    border: 1px solid #4A443E !important;
    border-radius: 12px !important;
    overflow: hidden;
}
section[data-testid="stSidebar"] [data-testid="stExpander"] details,
section[data-testid="stSidebar"] [data-testid="stExpander"] details summary {
    background-color: #3A3531 !important;
    color: #F5EFEA !important;
}
section[data-testid="stSidebar"] [data-testid="stExpander"] details summary:hover {
    background-color: #46403B !important;
}
section[data-testid="stSidebar"] [data-testid="stExpander"] details summary svg {
    fill: #F5EFEA !important;
    color: #F5EFEA !important;
}
section[data-testid="stSidebar"] [data-testid="stExpanderDetails"] {
    background-color: #2C2926 !important;
}
section[data-testid="stSidebar"] code {
    background-color: #4A423B !important;
    color: #F5DEC9 !important;
    padding: 1px 5px;
    border-radius: 4px;
    font-size: 11px;
}

/* タイトル */
h1 {
    color: #1F1D1B;
    font-weight: 400;
    letter-spacing: 1.2px;
    padding-bottom: 4px;
    font-size: 26px !important;
    margin-bottom: 0 !important;
}

/* 解析ボタン（primary） */
button[kind="primary"],
button[data-testid="stBaseButton-primary"],
button[data-testid="stBaseButton-primaryFormSubmit"] {
    background: linear-gradient(to right, #2B2826, #4A433E) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 30px !important;
    padding: 12px 30px !important;
    font-size: 15px !important;
    font-weight: 500 !important;
    letter-spacing: 1px !important;
    box-shadow: 0 6px 12px rgba(38,36,34,0.12) !important;
}
button[kind="primary"] p,
button[data-testid="stBaseButton-primary"] p,
button[data-testid="stBaseButton-primaryFormSubmit"] p {
    color: #FFFFFF !important;
}

/* クリアボタン（secondary） */
button[kind="secondary"],
button[data-testid="stBaseButton-secondary"],
button[data-testid="stBaseButton-secondaryFormSubmit"] {
    background: #FFFFFF !important;
    color: #4A433E !important;
    border: 1px solid #D5CEC7 !important;
    border-radius: 30px !important;
    padding: 12px 30px !important;
    font-size: 15px !important;
    font-weight: 500 !important;
    letter-spacing: 1px !important;
}

/* テキスト入力エリア */
.stTextInput input, .stTextArea textarea {
    border-radius: 12px;
    border: 1px solid #E2DDD7;
    background-color: #FFFFFF;
    padding: 12px 15px;
    font-size: 14px;
    line-height: 1.6;
}
.stTextInput input:focus, .stTextArea textarea:focus {
    border-color: #4A433E;
    box-shadow: 0 0 0 1px #4A433E;
}

/* メトリクス */
div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border-radius: 16px;
    padding: 20px;
    box-shadow: 0 4px 14px rgba(0,0,0,0.03);
    border: 1px solid #EFEAE4;
    border-left: none;
    text-align: center;
}
div[data-testid="stMetricLabel"] {
    justify-content: center;
    color: #777777;
    font-weight: 400;
    letter-spacing: 0.5px;
}

/* 個別成分のカードUI化 */
div[data-testid="stVerticalBlock"] > div > div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 16px;
    border: 1px solid #EFEAE4;
    box-shadow: 0 4px 14px rgba(0,0,0,0.03);
    background-color: #FFFFFF;
    padding: 10px;
}

/* =========================================================
   ★ PDF出力用（印刷時）の最適化CSS（強制改ページ設計）
   ========================================================= */
@media print {
    @page {
        size: A4 portrait;
        margin: 10mm;
    }
    [data-testid="stSidebar"],
    header,
    .stTextInput,
    .stTextArea,
    .stButton,
    [data-testid="stForm"],
    iframe,
    hr {
        display: none !important;
    }
    .block-container {
        zoom: 0.72 !important;
        padding-top: 0 !important;
        padding-bottom: 0 !important;
        max-width: 100% !important;
    }
    .stApp, .main {
        background-color: #FFFFFF !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        box-shadow: none !important;
        border: 1px solid #DDDDDD !important;
        margin-bottom: 10px !important;
    }
    img {
        max-width: 100% !important;
        height: auto !important;
        display: block !important;
        margin: 0 auto !important;
    }
}
</style>
""", unsafe_allow_html=True)


# -------------------------
# 1. テキスト分割＆データベース読み込み
# -------------------------
def normalize_text(text):
    return unicodedata.normalize('NFKC', text).strip().upper()

def split_ingredients(text):
    """カッコ内のカンマおよび化学名の位置番号カンマ（1,6- / 2,4- / N,N- 等）を保護して分割"""
    result = []
    current = []
    depth = 0
    n = len(text)
    for i, ch in enumerate(text):
        if ch in '([（［':
            depth += 1
            current.append(ch)
        elif ch in ')]）］':
            depth = max(0, depth - 1)
            current.append(ch)
        elif ch in ',、' and depth == 0:
            prev_ch = text[i - 1] if i > 0 else ''
            next_ch = text[i + 1] if i + 1 < n else ''
            is_locant_num = prev_ch.isdigit() and next_ch.isdigit()
            is_locant_nn = (prev_ch in 'NnＮｎ') and (next_ch in 'NnＮｎ') and (i + 2 < n and text[i + 2] in '-－')
            if is_locant_num or is_locant_nn:
                current.append(ch)
            else:
                token = ''.join(current).strip()
                if token:
                    result.append(token)
                current = []
        else:
            current.append(ch)
    token = ''.join(current).strip()
    if token:
        result.append(token)
    return result

@st.cache_data(ttl=300, show_spinner=False)
def load_database():
    db_list = []
    alias_lookup = {}
    file_path = 'database.csv'
    if os.path.exists(file_path):
        try:
            try:
                df = pd.read_csv(file_path, encoding='utf-8-sig')
            except UnicodeDecodeError:
                df = pd.read_csv(file_path, encoding='cp932')
                
            for _, row in df.iterrows():
                rep_name = str(row['代表名']).strip()
                raw_aliases = split_ingredients(str(row['別名リスト']))
                search_aliases = list(dict.fromkeys([rep_name] + raw_aliases))
                
                category = '通常'
                if '区分' in df.columns and pd.notna(row['区分']) and str(row['区分']).strip():
                    category = str(row['区分']).strip()
                
                norm_aliases = [normalize_text(a) for a in search_aliases]
                item_obj = {
                    '代表名': rep_name,
                    '別名リスト': search_aliases,
                    '表示用別名': raw_aliases[0] if raw_aliases else rep_name,
                    'MW': float(row['MW']),
                    'EC3': float(row['EC3']),
                    'PII': float(row['PII']),
                    '備考': str(row['備考']) if pd.notna(row['備考']) else '',
                    '区分': category,
                    '検索用文字列': " ".join(norm_aliases)
                }
                db_list.append(item_obj)
                for na in norm_aliases:
                    if na not in alias_lookup:
                        alias_lookup[na] = item_obj
        except Exception as e:
            st.error(f"データベースの読み込み中にエラーが発生しました: {e}")
    return db_list, alias_lookup

db_data, alias_lookup = load_database()


# -------------------------
# 2. リスク計算関数
# -------------------------
def norm_mw(mw): 
    if mw >= 500:
        return 0.0
    score = 10.0 / (1.0 + math.exp(0.022 * (mw - 260)))
    return max(0.0, min(10.0, round(score, 1)))

def norm_ec3(ec3): 
    return max(0.0, min(10.0, round((35 - ec3) / 3.5, 1)))

def norm_pii(pii): 
    return max(0.0, min(10.0, round(pii * (10/8.0), 1)))

def calc_risk_index(mw, ec3, pii):
    s1 = norm_mw(mw)
    s2 = norm_ec3(ec3)
    s3 = norm_pii(pii)
    risk_idx = ((s1 * s2 + s2 * s3 + s3 * s1) / 300.0) * 100.0
    return round(risk_idx, 1), (s1, s2, s3)

def get_risk_color_and_label(risk_idx):
    if risk_idx < 15.0:
        return "#2ecc71", "SAFE / マイルド設計"
    elif risk_idx < 40.0:
        return "#f39c12", "CAUTION / やや注意"
    else:
        return "#e74c3c", "DANGER / 高リスク警戒"

def get_cat_comment(risk_idx):
    if risk_idx < 15.0:
        return "マイルドな処方設計にゃ！皮膚への負担が抑えられた構成だにゃ🐾"
    elif risk_idx < 40.0:
        return "やや注意が必要な成分が含まれているにゃ。皮膚への付着を避けて丁寧に施術するにゃ🐾"
    else:
        return "高リスク成分が検出されたにゃ！皮膚付着・未硬化ジェルの拭き取り残しに十分警戒するにゃ🐾"

def render_risk_bar(risk_idx):
    color, label = get_risk_color_and_label(risk_idx)
    cat_comment = get_cat_comment(risk_idx)
    cat_badge_html = ""
    if mascot_b64:
        cat_badge_html = (
            f'<div style="display:flex;align-items:center;gap:14px;margin-top:20px;padding:12px 18px;'
            f'background-color:#FAF8F5;border-radius:14px;border:1px solid #EFEAE4;">'
            f'<img src="{mascot_b64}" style="width:52px;height:52px;border-radius:50%;object-fit:cover;'
            f'background:#FFFFFF;border:2px solid {color};flex-shrink:0;margin:0 !important;" />'
            f'<div><div style="font-size:11px;font-weight:700;color:#8C7A6B;letter-spacing:1px;">データベース案内猫のひとこと</div>'
            f'<div style="font-size:13px;color:#333333;margin-top:2px;">{cat_comment}</div></div></div>'
        )
    bar_html = (
        f'<div style="margin:10px 0 30px 0;padding:30px 35px;background:#ffffff;border-radius:20px;'
        f'box-shadow:0 8px 24px rgba(0,0,0,0.04);border:1px solid #EFEAE4;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:15px;">'
        f'<span style="font-size:14px;font-weight:600;color:#888;letter-spacing:2px;">TOTAL RISK SCORE</span>'
        f'<span style="font-size:38px;font-weight:300;color:{color};line-height:1;">{risk_idx}'
        f'<span style="font-size:20px;font-weight:400;color:#BBBBBB;margin-left:6px;">%</span></span></div>'
        f'<div style="width:100%;background-color:#F0EDE9;border-radius:20px;height:10px;overflow:hidden;position:relative;">'
        f'<div style="width:{min(risk_idx, 100.0)}%;background-color:{color};height:100%;border-radius:20px;"></div></div>'
        f'<div style="display:flex;justify-content:space-between;margin-top:15px;font-size:11px;font-weight:500;letter-spacing:1px;">'
        f'<span style="color:#AAAAAA;">0% (安全)</span>'
        f'<span style="color:{color};font-weight:700;letter-spacing:1.5px;">{label}</span>'
        f'<span style="color:#AAAAAA;">100% (極大リスク)</span></div>'
        f'{cat_badge_html}</div>'
    )
    st.markdown(bar_html, unsafe_allow_html=True)

def create_radar_chart(mw, ec3, pii, title="", figsize=(4.2, 4.2), font_size=9):
    risk_idx, (s1, s2, s3) = calc_risk_index(mw, ec3, pii)
    risk_scores = [s1, s2, s3]
    labels = ['浸透リスク\n(小MW)', 'アレルギー\n(低EC3)', '一次刺激\n(高PII)']
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    
    risk_scores += risk_scores[:1]
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    
    plt.xticks(angles[:-1], labels, fontsize=font_size, fontweight='400', color='#555555')
    ax.set_rlabel_position(0)
    plt.yticks([2, 4, 6, 8, 10], ["2", "4", "6", "8", "MAX"], color="#CCCCCC", size=font_size-2)
    plt.ylim(0, 10)
    
    color, _ = get_risk_color_and_label(risk_idx)
        
    ax.plot(angles, risk_scores, color=color, linewidth=1.5, linestyle='solid')
    ax.fill(angles, risk_scores, color=color, alpha=0.2)
    
    ax.spines['polar'].set_color('#E0E0E0')
    ax.grid(color='#EAEAEA')
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FFFFFF')
    
    if title:
        plt.title(title, size=font_size+2, fontweight='300', pad=15, color='#333333')
        
    plt.tight_layout()
    return fig, risk_idx, (s1, s2, s3)

def render_pdf_export_button():
    components.html(
        """
        <style>
        .print-btn {
            background: linear-gradient(to right, #2B2826, #4A433E);
            color: white;
            border: none;
            border-radius: 30px;
            padding: 15px 30px;
            font-size: 16px;
            font-weight: 500;
            letter-spacing: 2px;
            cursor: pointer;
            width: 100%;
            font-family: 'Helvetica Neue', sans-serif;
            box-shadow: 0 6px 12px rgba(0,0,0,0.1);
            margin-top: 10px;
        }
        </style>
        <button class="print-btn" onclick="window.parent.print()">🖨️ REPORT PDF EXPORT / レポートを出力</button>
        """,
        height=80
    )


# -------------------------
# 3. UIとメインロジック
# -------------------------
if not db_data:
    st.error("🚨 データベースファイル (`database.csv`) が見つかりません。")
    st.stop()

def clear_text():
    st.session_state['product_name'] = ""
    st.session_state['input_area'] = ""

if 'product_name' not in st.session_state:
    st.session_state['product_name'] = ""

if 'input_area' not in st.session_state:
    st.session_state['input_area'] = "ウレタンアクリレート, メタクリル酸2-ヒドロキシエチル, 酸化チタン, 赤色202号, TPO, 酢酸エチル"

# --- サイドバー（GEL NAIL DB ＋ データベース案内猫） ---
sidebar_logo_html = (
    f'<img src="{icon_b64}" style="width:40px;height:40px;border-radius:10px;background:#FFFFFF;padding:2px;object-fit:contain;" />'
    if icon_b64 else '<span style="font-size:24px;">🐾</span>'
)
st.sidebar.markdown(
    f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:16px;">'
    f'{sidebar_logo_html}'
    f'<div style="font-size:19px;font-weight:700;letter-spacing:1.5px;color:#F7F3EE;">GEL NAIL DB</div>'
    f'</div>',
    unsafe_allow_html=True
)

if mascot_b64:
    st.sidebar.markdown(
        f'<div style="display:flex;align-items:center;gap:12px;padding:12px 14px;background:#34302C;'
        f'border-radius:14px;border:1px solid #4A443E;margin-bottom:16px;">'
        f'<img src="{mascot_b64}" style="width:60px;height:60px;border-radius:12px;background:#FFFFFF;object-fit:cover;flex-shrink:0;" />'
        f'<div><div style="font-size:13px;font-weight:700;color:#F5DEC9;">データベース案内猫</div>'
        f'<div style="font-size:11px;color:#D8CFC7;line-height:1.45;margin-top:3px;">成分の調査はお任せにゃ！</div></div></div>',
        unsafe_allow_html=True
    )

st.sidebar.markdown(
    f'<div style="padding:10px 14px;background:#3B3530;border-radius:10px;margin-bottom:14px;'
    f'font-size:13px;color:#F3EFEA;text-align:center;">登録済み成分：<strong>{len(db_data)}種類</strong></div>',
    unsafe_allow_html=True
)

search_filter = st.sidebar.text_input("データベース内を検索", placeholder="例: メタクリル酸")
norm_filter = normalize_text(search_filter) if search_filter else ""

with st.sidebar.expander("登録済み全成分リスト", expanded=bool(norm_filter)):
    lines = []
    for item in db_data:
        if not norm_filter or norm_filter in item['検索用文字列']:
            rep_esc = html.escape(item['代表名'])
            alias_esc = html.escape(item['表示用別名'])
            cat_tag = f' <code>[{html.escape(item["区分"])}]</code>' if item['区分'] in ('開始剤', '安定剤', '基剤') else ''
            lines.append(f'・<strong>{rep_esc}</strong> ({alias_esc}){cat_tag}')
    if lines:
        st.markdown('<div style="font-size:12px;line-height:1.75;color:#E8E2DC;">' + '<br>'.join(lines) + '</div>', unsafe_allow_html=True)
    else:
        st.caption("該当する成分が見つかりませんでした。")

# --- メインヘッダー ---
header_icon_html = (
    f'<img src="{icon_b64}" style="width:64px;height:64px;border-radius:16px;background:#FFFFFF;'
    f'padding:4px;border:1px solid #EAE4DC;box-shadow:0 4px 10px rgba(0,0,0,0.05);object-fit:contain;flex-shrink:0;" />'
    if icon_b64 else ''
)
st.markdown(
    f'<div style="display:flex;align-items:center;gap:16px;margin-bottom:22px;">'
    f'{header_icon_html}'
    f'<div>'
    f'<div style="font-size:12px;font-weight:700;color:#8C7A6B;letter-spacing:2px;margin-bottom:3px;">GEL NAIL DB &bull; INGREDIENT RISK SIMULATOR</div>'
    f'<h1 style="margin:0;padding:0;font-size:26px;font-weight:400;color:#1F1D1B;">成分から導き出す、次世代の安全性評価プロファイル</h1>'
    f'</div></div>',
    unsafe_allow_html=True
)

with st.form("analysis_form", clear_on_submit=False, border=False):
    product_name = st.text_input(
        "製品名（任意・レポートおよびログに反映されます）",
        key="product_name",
        placeholder="例: KLOS ベースジェル 01"
    )
    input_text = st.text_area(
        "成分表（カンマまたは読点区切り）を入力してください",
        key="input_area",
        height=120
    )
    col1, col2 = st.columns([4, 1])
    with col1:
        analyze_submitted = st.form_submit_button("ANALYSIS / 解析を実行", type="primary", use_container_width=True)
    with col2:
        st.form_submit_button("CLEAR", type="secondary", use_container_width=True, on_click=clear_text)

if analyze_submitted:
    parsed_components = split_ingredients(input_text)
    
    if not parsed_components:
        st.warning("成分が入力されていません。")
        st.stop()

    matched_data = []
    unmatched_names = []
    all_analyzed_names = []
    matched_names_set = set()
    
    for comp in parsed_components:
        norm_comp = normalize_text(comp)
        found_item = alias_lookup.get(norm_comp)
        
        if found_item:
            rep = found_item['代表名']
            all_analyzed_names.append(rep)
            if rep not in matched_names_set:
                matched_names_set.add(rep)
                matched_data.append({
                    '成分名': rep,
                    '表示用名称': rep,
                    'MW': found_item['MW'],
                    'EC3': found_item['EC3'],
                    'PII': found_item['PII'],
                    '備考': found_item.get('備考', ''),
                    '区分': found_item.get('区分', '通常')
                })
        else:
            unmatched_names.append(comp)
            all_analyzed_names.append(f"【未】{comp}")

    def log_to_spreadsheet(component_list, prod_name=""):
        if not component_list:
            return
        clean_prod = prod_name.strip()
        if clean_prod:
            safe_prod = clean_prod.replace(",", " ").replace("、", " ")
            current_list_str = f"【製品: {safe_prod}】, " + ",".join(component_list)
        else:
            current_list_str = ",".join(component_list)
            
        if st.session_state.get('last_logged_list') == current_list_str:
            return
        url = "https://docs.google.com/forms/d/e/1FAIpQLSdiSHSWGtG2th3k5uvU5lOujfDGjLqLXIUHIt-olNK4RxCJtg/formResponse"
        form_data = {"entry.796504215": current_list_str}
        try:
            requests.post(url, data=form_data, timeout=3)
            st.session_state['last_logged_list'] = current_list_str
        except Exception:
            pass

    log_to_spreadsheet(all_analyzed_names, product_name)

    if unmatched_names:
        st.error(f"🚨 **データベース未登録**: 以下の {len(unmatched_names)} 成分がデータベースに見つかりませんでした。")
        st.code("\n".join(unmatched_names), language="text")
        st.caption("※管理者のダッシュボードに報告しました。順次データベースへ追加されます。")

    # -------------------------
    # 4. 評価とチャート描画
    # -------------------------
    if matched_data:
        df_matched = pd.DataFrame(matched_data)
        safe_product_name = html.escape(product_name.strip())
        
        st.divider()
        
        if safe_product_name:
            st.markdown(
                f'<div style="margin-bottom:20px;padding:14px 24px;background-color:#FFFFFF;'
                f'border-left:4px solid #4A433E;border-radius:10px;box-shadow:0 4px 12px rgba(0,0,0,0.03);">'
                f'<span style="font-size:11px;font-weight:600;color:#8C7A6B;letter-spacing:2px;display:block;margin-bottom:4px;">TARGET PRODUCT / 評価対象製品</span>'
                f'<span style="font-size:20px;font-weight:500;color:#111;letter-spacing:0.5px;">{safe_product_name}</span>'
                f'</div>',
                unsafe_allow_html=True
            )
            
        st.markdown("<h3 style='color:#333; font-weight:400; letter-spacing:1px; margin-bottom:15px;'>01. 総合評価プロファイル</h3>", unsafe_allow_html=True)
        
        # ★ 浸透リスク（最小MW）は微量配合成分（開始剤・安定剤）および水性安全基剤（基剤）を除外
        #   ※揮発性溶剤は皮膚バリア破壊・浸透促進リスクを考慮し厳格に評価対象へ含める
        df_mw_target = df_matched[~df_matched['区分'].isin(['開始剤', '安定剤', '基剤'])]
        if df_mw_target.empty:
            df_mw_target = df_matched

        # ★ アレルギー（最低EC3）は極微量（ppmレベル）の安定剤（重合禁止剤）を除外（運用案B）
        df_ec3_target = df_matched[df_matched['区分'] != '安定剤']
        if df_ec3_target.empty:
            df_ec3_target = df_matched

        worst_mw = df_mw_target['MW'].min()
        worst_mw_name = df_mw_target.loc[df_mw_target['MW'].idxmin()]['表示用名称']
        
        worst_ec3 = df_ec3_target['EC3'].min()
        worst_ec3_name = df_ec3_target.loc[df_ec3_target['EC3'].idxmin()]['表示用名称']
        
        worst_pii = df_matched['PII'].max()
        worst_pii_name = df_matched.loc[df_matched['PII'].idxmax()]['表示用名称']
        
        total_risk_idx, (ts1, ts2, ts3) = calc_risk_index(worst_mw, worst_ec3, worst_pii)
        
        render_risk_bar(total_risk_idx)
        
        col1, col2, col3 = st.columns(3)
        col1.metric("浸透リスク (最小MW)", f"{worst_mw} Da", f"原因: {worst_mw_name}", delta_color="inverse")
        col2.metric("アレルギー (最低EC3)", f"{worst_ec3} %", f"原因: {worst_ec3_name}", delta_color="inverse")
        col3.metric("刺激リスク (最高PII)", f"{worst_pii}", f"原因: {worst_pii_name}", delta_color="inverse")
        
        st.markdown("<p style='font-size: 11px; color: #888; margin-top: 8px; margin-bottom: 12px;'>※総合評価における浸透リスク（最小MW）は、主成分の設計を正確に評価するため光重合開始剤・安定剤・水性安全基剤を除外して算出しています（揮発性溶剤によるバリア破壊・浸透促進リスクは評価対象に含めています）。また、極微量（ppmレベル）配合の安定剤（重合禁止剤）は総合アレルギー（最低EC3）からも除外し、個別カードにて原体リスクを表示しています。</p>", unsafe_allow_html=True)
        
        # ★ 共存シナジー警告（スコア帯を問わず常時判定・重度刺激 PII >= 5.0 [Draize Severe] のみに厳選）
        # ① 高浸透 × 重度刺激: s1 >= 6.0 (MW <= 242 Da) かつ PII >= 5.0 (s3 >= 6.2)
        # ② 重度刺激 × 強感作: PII >= 5.0 (s3 >= 6.2) かつ s2 >= 6.0 (EC3 <= 14.0%)
        has_pen_irr = (ts1 >= 6.0 and worst_pii >= 5.0)
        has_irr_sen = (worst_pii >= 5.0 and ts2 >= 6.0)

        if has_pen_irr and has_irr_sen:
            st.error(
                f"🚨 **複合シナジー警戒（高浸透 × 重度刺激 × 強感作）**\n\n"
                f"低分子による浸透（{worst_mw_name}）・重度刺激／腐食性による皮膚バリア損傷（{worst_pii_name}：PII {worst_pii}）・強い感作性（{worst_ec3_name}）がすべて共存しています。"
                f"強い炎症反応が免疫系を活性化し、低分子アレルゲンの深部浸透と相まって、重篤な接触皮膚炎や化学刺激を引き起こす極めて高いリスクがあります。"
            )
        elif has_pen_irr:
            st.warning(
                f"🔥 **深部刺激・浸透促進警告（高浸透 × 重度刺激）**\n\n"
                f"浸透性の高い成分（{worst_mw_name}：MW {worst_mw} Da）と重度刺激性成分（{worst_pii_name}：PII {worst_pii}）が共存しています。"
                f"角質バリアの深部まで強刺激物質が到達しやすくなり、強い炎症や一次刺激性接触皮膚炎（ICD）のリスクが相対的に高まります。"
            )
        elif has_irr_sen:
            st.warning(
                f"⚡ **バリア破壊・感作促進警告（重度刺激 × 強感作）**\n\n"
                f"重度刺激性成分（{worst_pii_name}：PII {worst_pii}）と感作性の強い成分（{worst_ec3_name}：EC3 {worst_ec3}%）が共存しています。"
                f"強い刺激によるバリア破壊と炎症シグナル（Danger Signal）によって免疫系が活性化され、通常より低濃度でもアレルギー感作が成立しやすくなります。"
            )
        elif total_risk_idx < 25.0 and max(ts1, ts2, ts3) >= 8.0:
            st.warning("⚠️ **単一リスク突出警告**: 総合リスクは低めですが、特定のリスク項目が極めて高い水準にあります。")
        
        fig_total, _, _ = create_radar_chart(worst_mw, worst_ec3, worst_pii, title="全体のリスクバランス", figsize=(5.0, 5.0), font_size=10)
        
        _, center_col, _ = st.columns([1, 2, 1])
        with center_col:
            st.pyplot(fig_total)
            plt.close(fig_total)

        # ★ ここで強制改ページ（1ページ目はここまで。以降は次のページから開始）
        st.markdown('<div style="page-break-before: always; clear: both;"></div>', unsafe_allow_html=True)
        
        st.divider()
        product_sub_label = f"<span style='font-size: 14px; color: #777; font-weight: 400; margin-left: 12px;'>— {safe_product_name}</span>" if safe_product_name else ""
        st.markdown(f"<h3 style='color:#333; font-weight:400; letter-spacing:1px; margin-bottom:15px;'>02. 成分別 リスクプロファイル{product_sub_label}</h3>", unsafe_allow_html=True)
        
        # ★ 1ページに最大6個（2行×3列）ずつ出力し、6個ごとに強制改ページを入れるロジック
        items_per_page = 6
        cols_per_row = 3
        
        for page_start in range(0, len(matched_data), items_per_page):
            if page_start > 0:
                st.markdown('<div style="page-break-before: always; clear: both;"></div>', unsafe_allow_html=True)
            
            page_items = matched_data[page_start:page_start+items_per_page]
            
            for row_start in range(0, len(page_items), cols_per_row):
                cols = st.columns(cols_per_row)
                row_items = page_items[row_start:row_start+cols_per_row]
                
                for j, item in enumerate(row_items):
                    with cols[j]:
                        with st.container(border=True):
                            fig_indiv, indiv_risk_idx, (is1, is2, is3) = create_radar_chart(
                                item['MW'], item['EC3'], item['PII'], figsize=(3.8, 3.8), font_size=8
                            )
                            st.markdown(f"<div style='font-size:14px; font-weight:600; color:#333; text-align:center;'>{html.escape(item['表示用名称'])}</div>", unsafe_allow_html=True)
                            st.markdown(f"<div style='font-size:12px; color:#888; text-align:center; margin-bottom:10px;'>リスク指数: <span style='color:#333; font-weight:bold;'>{indiv_risk_idx}%</span></div>", unsafe_allow_html=True)
                            
                            if indiv_risk_idx < 25.0 and max(is1, is2, is3) >= 8.0:
                                st.caption("🚨 **要注意成分**")
                                
                            st.pyplot(fig_indiv)
                            plt.close(fig_indiv)
                            st.caption(f"MW: **{item['MW']} Da** | EC3: **{item['EC3']}%** | PII: **{item['PII']}**")
                            if item['備考']:
                                st.markdown(f"<div style='font-size:11px; color:#666; padding:8px; background:#FAF8F5; border-radius:6px;'>{html.escape(item['備考'])}</div>", unsafe_allow_html=True)
        
        # 最後に免責事項を配置
        disclaimer_html = (
            '<div style="page-break-inside:avoid;margin-top:40px;padding:20px;border:1px solid #EAEAEA;'
            'border-radius:8px;background-color:#FAFAFC;font-size:11px;color:#888;line-height:1.6;text-align:justify;">'
            '<strong style="color:#555;letter-spacing:1px;">DISCLAIMER / 免責事項</strong><br>'
            '本シミュレーターは、各成分の特性データ（分子量・EC3・PII等）および独自のアルゴリズムに基づき、理論的なリスクスコアを算出するツールです。'
            '本評価結果は製品の絶対的な安全性を保証・証明するものではなく、アレルギー等の皮膚トラブルが一切発生しないことをお約束するものではありません。'
            '実際の製品の安全性は、配合バランス、硬化条件、およびご使用される方の体質・健康状態により異なります。'
            '本データはあくまで成分設計および安全性評価のための参考情報としてご活用ください。</div>'
        )
        st.markdown(disclaimer_html, unsafe_allow_html=True)
        
        render_pdf_export_button()
