"""公開デモをブラウザで開いて、PC とスマートフォンの表示で一通り操作できるかを確かめる。

    pip install playwright && playwright install chromium
    python scripts/verify_demo.py https://tatsuyaiino.github.io/shirube-rag/
    python scripts/verify_demo.py http://127.0.0.1:8000/ --shots docs/images/check

確かめること（PC 1280×900 とスマートフォン 390×844・タッチ操作）
- ログインなしで開け、検索モデルを読み込んで最初の例の回答が出る
- 「公開デモ（抜粋モード）」の表示があり、Claude を使う操作と、範囲外の質問の例（断る判定が動かないため）が出ていない
- 例の質問を押すと、回答・根拠の印・根拠の検証・候補の順位の図が出る
- 評価の画面で「1段目を測る」を押すと、5 つの設定すべてが Python 版と一致する
- 仕組み・文書・コードの画面が開ける
- ページのエラー（console.error・例外）が出ない
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

VIEWPORTS = {
    "pc": {"viewport": {"width": 1280, "height": 900}, "device_scale_factor": 1},
    "phone": {"viewport": {"width": 390, "height": 844}, "device_scale_factor": 2, "is_mobile": True, "has_touch": True},
}


def check(page, url: str, kind: str, shots: Path | None) -> dict:
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(f"exception: {e}"))
    page.on("console", lambda m: m.type == "error" and errors.append(f"console: {m.text[:200]}"))
    result: dict = {"view": kind}
    resp = page.goto(url, wait_until="domcontentloaded")
    result["http_status"] = resp.status if resp else None
    page.wait_for_function("() => document.querySelector('#loadbar')?.hidden === true && document.querySelector('.sent, .abstain')", timeout=120_000)
    banner = page.locator("#modebar").inner_text() if page.locator("#modebar").is_visible() else ""
    result["mode_banner"] = "抜粋モード" in banner and "規程にない質問を断る判定は動かない" in banner
    result["claude_option_hidden"] = not page.locator("#optrr").is_visible()
    result["no_out_of_scope_example"] = not any("社員食堂" in t for t in page.locator(".chip").all_inner_texts())

    chip = page.locator(".chip").nth(1)  # テレワークは週に何日までできますか？
    chip.tap() if kind == "phone" else chip.click()
    page.wait_for_function("() => document.querySelector('#status').textContent.includes('完了')", timeout=30_000)
    result["answer"] = page.locator("#answer .sent").first.inner_text()[:80]
    result["citation_stamps"] = page.locator("#answer .stamp").count()
    result["grounding_shown"] = page.locator("#answer .verdict").count() == 1
    result["rank_flow_boxes"] = page.locator("#flowsvg rect").count()
    if shots:
        page.screenshot(path=str(shots / f"{kind}-ask.png"), full_page=False)

    page.evaluate("() => { location.hash = '#eval'; }")
    page.locator("#runlocal").click()
    page.wait_for_function("() => document.querySelectorAll('#localtable tr').length >= 6", timeout=30_000)
    result["browser_eval_matches_python"] = page.locator("#localtable td", has_text="一致").count()
    if shots:
        page.screenshot(path=str(shots / f"{kind}-eval.png"), full_page=False)

    page.evaluate("() => { location.hash = '#how'; }")
    page.wait_for_timeout(400)
    result["how_stations"] = page.locator("#metrosvg circle").count()
    page.evaluate("() => { location.hash = '#docs'; }")
    page.locator("#doclist button").nth(2).click()
    result["doc_chunks_shown"] = page.locator("#chunkview .chunk").count()
    page.evaluate("() => { location.hash = '#code'; }")
    page.wait_for_function("() => document.querySelector('#codetext').textContent.includes('class Retriever')", timeout=20_000)
    result["code_viewer"] = True
    result["page_errors"] = errors
    result["ok"] = (
        result["http_status"] == 200 and result["mode_banner"] and result["claude_option_hidden"] and result["no_out_of_scope_example"] and result["citation_stamps"] > 0
        and result["grounding_shown"] and result["rank_flow_boxes"] > 0 and result["browser_eval_matches_python"] == 5
        and result["how_stations"] == 6 and result["doc_chunks_shown"] > 0 and not errors
    )
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="公開デモの動作確認")
    ap.add_argument("url")
    ap.add_argument("--shots", help="画面の画像を保存するフォルダ")
    ap.add_argument("--proxy", help="ブラウザの通信に使うプロキシ（必要な環境だけ）")
    args = ap.parse_args(argv)
    shots = Path(args.shots) if args.shots else None
    if shots:
        shots.mkdir(parents=True, exist_ok=True)
    results = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(proxy={"server": args.proxy} if args.proxy else None)
        for kind, opts in VIEWPORTS.items():
            ctx = browser.new_context(locale="ja-JP", **opts)  # ログインしていない新しいブラウザ（クッキーなし）
            results.append(check(ctx.new_page(), args.url, kind, shots))
            ctx.close()
        browser.close()
    print(json.dumps(results, ensure_ascii=False, indent=1))
    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
