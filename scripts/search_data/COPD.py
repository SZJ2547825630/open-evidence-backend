import re
import shutil
import subprocess
import time
import urllib.parse
from pathlib import Path
from typing import List, Tuple

import requests
from bs4 import BeautifulSoup

# 使用 verify=False 时关闭 SSL 警告
requests.packages.urllib3.disable_warnings(  # type: ignore[attr-defined]
    requests.packages.urllib3.exceptions.InsecureRequestWarning
)

# 设置要解析的集合页
INDEX_URLS = [
    "http://182.92.80.103/sfy/sfy2024cr/2024.html",
    "http://182.92.80.103/sfy/sfy2024ek/2024.html"
]

# 尽量模拟浏览器，减少被网关/反爬返回 502 的可能
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/123.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Accept-Encoding": "gzip, deflate",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1",
}

# 请求间隔（秒），避免短时间大量请求触发网关限流/502
REQUEST_DELAY = 1.0
# 502/5xx 重试次数与间隔
MAX_RETRIES = 3
RETRY_DELAY = 2.0

# 下载配置：未安装 BaiduPCS-Go 时仅收集链接，不报错
# 若需用 BaiduPCS-Go 下载，请先安装并加入 PATH: https://github.com/qjfoidnh/BaiduPCS-Go
BAIDUPCS_GO_PATH: str | None = "/opt/homebrew/bin/baidupcs-go"  # 例如 "/usr/local/bin/BaiduPCS-Go"，None 表示自动从 PATH 查找
# 将解析到的分享链接写入该文件（便于手动下载或后续脚本使用），None 表示不写入
LINKS_OUTPUT_FILE: str | None = "COPD_baidu_links.txt"
# 转存后下载到本地的目录。None 表示使用 BaiduPCS-Go 默认（见下方说明）
DOWNLOAD_SAVE_DIR: str | None = "./COPD_guides" # 例如 "./COPD_guides"，需为绝对路径或相对当前工作目录
# 转存后是否加 --download 尝试下载到本地（部分版本此选项有 bug，转存后文件在你网盘里）
USE_TRANSFER_DOWNLOAD: bool = False
# 网盘内转存目标目录，如 "/COPD" 表示转存到网盘根目录下的 COPD 文件夹（需先手动在网盘创建或由脚本尝试 mkdir）
# None 表示转存到网盘默认位置（主目录）
PAN_SAVE_DIR: str | None = "/COPD"
# 每个转存/下载完成后的等待秒数，再处理下一个（流量管控，避免并发拉满）
TRANSFER_DELAY: float = 5.0
# 仅转存（USE_TRANSFER_DOWNLOAD=False）时的等待秒数，默认 0 表示不等待
TRANSFER_DELAY_ONLY: float = 0.0


def _get_session() -> requests.Session:
    """使用 Session 复用连接和 Cookie，更接近浏览器行为。"""
    s = requests.Session()
    s.headers.update(HEADERS)
    s.verify = False
    return s


def _get_with_retry(
    session: requests.Session, url: str, referer: str | None = None
) -> requests.Response | None:
    """带重试的 GET；遇到 502/5xx 时等待后重试。"""
    extra = {"Referer": referer} if referer else {}
    for attempt in range(MAX_RETRIES):
        try:
            resp = session.get(url, timeout=15, headers=extra)
            if 500 <= resp.status_code < 600:
                if attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_DELAY)
                    continue
                resp.raise_for_status()
            else:
                resp.raise_for_status()
            return resp
        except requests.RequestException as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY)
                continue
            raise e
    return None


def extract_links(session: requests.Session, page_url: str) -> List[str]:
    """从集合页提取子链接，返回完整URL列表。"""
    try:
        resp = _get_with_retry(session, page_url)
        if resp is None:
            return []
    except Exception as e:
        print(f"访问 {page_url} 失败: {e}")
        return []
    soup = BeautifulSoup(resp.text, "html.parser")
    links = []
    for a in soup.find_all("a", href=True):
        href = a['href']
        # 构建绝对链接
        links.append(urllib.parse.urljoin(page_url, href))
    return links


def _pwd_from_url(url: str) -> str:
    """从百度网盘分享链接的 ?pwd=xxx 中解析提取码。"""
    parsed = urllib.parse.urlparse(url)
    qs = urllib.parse.parse_qs(parsed.query)
    return (qs.get("pwd") or [None])[0] or ""


def _base_share_url(url: str) -> str:
    """去掉查询串，只保留 协议+域名+路径，避免 ?pwd= 等导致「链接或提取码非法」。"""
    parsed = urllib.parse.urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"


def parse_baidu_links(session: requests.Session, detail_url: str) -> List[Tuple[str, str]]:
    """解析子链接页面，返回百度网盘分享链接及提取码的元组列表。
    提取码优先从链接自身的 ?pwd=xxx 读取，其次从页面文案「提取码: xxx」等匹配。
    """
    referer = urllib.parse.urljoin(detail_url, "2024.html")
    try:
        resp = _get_with_retry(session, detail_url, referer=referer)
        if resp is None:
            return []
    except Exception as e:
        print(f"访问 {detail_url} 失败: {e}")
        return []
    html = resp.text
    soup = BeautifulSoup(html, "html.parser")

    # 从 <a href="..."> 取完整链接，保留 ?pwd=xxx；同一分享（同 path）只保留一条，优先保留带提取码的
    seen: dict[str, Tuple[str, str]] = {}
    for a in soup.find_all("a", href=True):
        href = a.get("href", "").strip()
        full_url = urllib.parse.urljoin(detail_url, href)
        if "pan.baidu.com/s/" not in full_url:
            continue
        parsed = urllib.parse.urlparse(full_url)
        base = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
        pwd = _pwd_from_url(full_url)
        if base not in seen or (pwd and not seen[base][1]):
            seen[base] = (full_url, pwd)
    links_with_pwd = list(seen.values())

    # 若未从 a 标签拿到任何链接，再回退到正则扫全文（仍尝试从 URL 取 pwd）
    if not links_with_pwd:
        raw_links = re.findall(
            r"https?://pan\.baidu\.com/s/[A-Za-z0-9_-]+(?:\?[^\"'<>\s]*)?", html
        )
        codes_from_page = re.findall(
            r"(提取码|密码)[：: ]*([0-9A-Za-z]{4})", html
        )
        code_values = [c[1] for c in codes_from_page]
        for i, link in enumerate(raw_links):
            pwd = _pwd_from_url(link) or (
                code_values[i] if i < len(code_values) else (code_values[0] if code_values else "")
            )
            links_with_pwd.append((link, pwd))

    # 若链接中无 pwd，用页面中解析到的第一个提取码作为默认（适用于整页共用一个码）
    if links_with_pwd:
        codes_from_page = re.findall(
            r"(提取码|密码)[：: ]*([0-9A-Za-z]{4})", html
        )
        default_code = (codes_from_page[0][1]) if codes_from_page else ""
        results = []
        for link, pwd in links_with_pwd:
            if not pwd and default_code:
                pwd = default_code
            results.append((link, pwd))
        return results
    return []

def _get_baidupcs_go() -> str | None:
    """返回 BaiduPCS-Go 可执行路径，未找到则返回 None。"""
    if BAIDUPCS_GO_PATH and Path(BAIDUPCS_GO_PATH).exists():
        return BAIDUPCS_GO_PATH
    return shutil.which("BaiduPCS-Go") or shutil.which("baidupcs-go")


def download_via_baidupcs(link: str, passwd: str) -> bool:
    """
    使用 BaiduPCS-Go 的 transfer 命令：先转存分享到你的网盘（可指定子目录），再视配置尝试下载到本地。
    未安装则跳过并返回 False。需先登录：BaiduPCS-Go login
    当前为串行：每次转存/下载结束后才返回，便于流量管控。
    """
    exe = _get_baidupcs_go()
    if not exe:
        return False
    # transfer 用法: transfer <分享链接> <提取码(如果有)>
    # 先切到网盘目标目录（transfer 只能转存到当前网盘目录）
    if PAN_SAVE_DIR:
        subprocess.run([exe, "cd", PAN_SAVE_DIR], check=False)
    # 始终传「干净」链接（无 query），提取码作为第二个位置参数传入
    base_link = _base_share_url(link)
    cmd = [exe, "transfer", base_link]
    if passwd:
        cmd.append(passwd)
    if USE_TRANSFER_DOWNLOAD:
        cmd.append("--download")
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        # 有些链接本身无效/已失效会报“链接地址或提取码非法”
        print(f"转存命令失败: {' '.join(cmd)}")
        if proc.stdout.strip():
            print(proc.stdout.strip())
        if proc.stderr.strip():
            print(proc.stderr.strip())
        return False
    return True


def main():
    session = _get_session()
    all_links = []
    for index_url in INDEX_URLS:
        print(f"解析集合页: {index_url}")
        time.sleep(REQUEST_DELAY)
        child_links = extract_links(session, index_url)
        for child in child_links:
            all_links.append(child)
    print(f"共发现 {len(all_links)} 个子链接\n")

    has_baidupcs = _get_baidupcs_go() is not None
    per_link_delay = TRANSFER_DELAY if USE_TRANSFER_DOWNLOAD else TRANSFER_DELAY_ONLY
    if not has_baidupcs:
        print("未检测到 BaiduPCS-Go，将仅收集链接不执行下载。安装后请将其加入 PATH。\n")
    else:
        exe = _get_baidupcs_go()
        if PAN_SAVE_DIR:
            subprocess.run([exe, "mkdir", PAN_SAVE_DIR], check=False)
            print(f"网盘转存目标目录: {PAN_SAVE_DIR}\n")
        if DOWNLOAD_SAVE_DIR:
            save_dir = Path(DOWNLOAD_SAVE_DIR).resolve()
            save_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run([exe, "config", "set", "--savedir", str(save_dir)], check=False)
            print(f"本地下载目录已设为: {save_dir}\n")
        if per_link_delay > 0:
            print(f"每个链接处理完后将等待 {per_link_delay} 秒再继续（流量管控）。\n")
        else:
            print("当前为快速模式：每个链接处理完后不额外等待。\n")

    collected: List[Tuple[str, str]] = []
    for detail_url in all_links:
        print(f"解析子链接: {detail_url}")
        time.sleep(REQUEST_DELAY)
        share_infos = parse_baidu_links(session, detail_url)
        for link, passwd in share_infos:
            print(f"发现分享链接: {link}, 提取码: {passwd or '(无)'}")
            collected.append((link, passwd or ""))
            if has_baidupcs:
                download_via_baidupcs(link, passwd)
                if per_link_delay > 0:
                    time.sleep(per_link_delay)

    if LINKS_OUTPUT_FILE and collected:
        out = Path(LINKS_OUTPUT_FILE)
        out.write_text(
            "\n".join(f"{link}\t{passwd}" for link, passwd in collected),
            encoding="utf-8",
        )
        print(f"\n已写入 {len(collected)} 条链接到: {out.absolute()}")

if __name__ == "__main__":
    main()