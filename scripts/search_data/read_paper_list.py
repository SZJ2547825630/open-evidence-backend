import asyncio
import re
from playwright.async_api import async_playwright

async def fetch_pdf_list(url: str, scroll_pause: float = 1.5, max_rounds: int = 100) -> list[str]:
    """
    使用 Playwright 打开 IMA 知识库分享链接，并自动滚动页面，收集页面上所有 PDF 文件的名称。

    Args:
        url (str): IMA 知识库分享链接，例如 https://ima.qq.com/wiki/?shareId=...
        scroll_pause (float): 每次滚动后等待的秒数，以便页面加载新内容。
        max_rounds (int): 最大滚动次数上限，防止进入无限循环。

    Returns:
        list[str]: 页面中发现的所有 PDF 文件名列表。
    """
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True)
        page = await browser.new_page()
        await page.goto(url, wait_until="networkidle")

        def extract_pdfs(html: str) -> list[str]:
            """从页面 HTML 中提取以 .pdf 结尾的文本"""
            matches = re.findall(r'>\\s*([^<>]+\\.pdf)\\s*<', html, flags=re.IGNORECASE)
            return [m.strip() for m in matches]

        html = await page.content()
        pdf_names = extract_pdfs(html)
        seen = set(pdf_names)

        # 反复滚动加载，直到没有出现新的 PDF 名称或达到最大滚动次数
        for _ in range(max_rounds):
            prev_count = len(seen)
            await page.evaluate("window.scrollTo(0, document.body.scrollHeight);")
            await page.wait_for_timeout(scroll_pause * 1000)
            html = await page.content()
            for name in extract_pdfs(html):
                if name not in seen:
                    seen.add(name)
            if len(seen) == prev_count:
                break

        await browser.close()
        return sorted(seen)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="从 IMA 知识库页面提取 PDF 文件名称。")
    parser.add_argument("--url", default="https://ima.qq.com/wiki/?shareId=b98a77e2709d395db8089f35db97eb8dcc71b364a034b5262b5f9d35e950bc0f",help="IMA 分享链接，如：https://ima.qq.com/wiki/?shareId=...")
    parser.add_argument("--output", "-o",help="可选参数：将结果保存到指定文件")
    args = parser.parse_args()

    pdf_list = asyncio.run(fetch_pdf_list(args.url))
    print(f"Found {len(pdf_list)} PDF files:")
    for pdf in pdf_list:
        print(pdf)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            for pdf in pdf_list:
                f.write(pdf + "\\n")
        print(f"Saved list to {args.output}")