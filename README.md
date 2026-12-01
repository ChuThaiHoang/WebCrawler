# WebCrawler v2.0 — Privacy-First Deep Research, Mắt Thần Vision & Model Training Toolkit

Công cụ hợp nhất gọn nhẹ cho **AI Agent & Model Training** (chỉ 2 phụ thuộc lõi `pillow` + `numpy`, không cần SDK MCP ngoài, hỗ trợ biên dịch thành nhị phân gốc).

## Tính năng cốt lõi

1. **Deep Research đa luồng & Bảo mật đa tầng ([webcrawler/web_research.py](webcrawler/web_research.py)):**
   - Tìm kiếm tự động failover: `SearXNG → Tavily → Brave → DuckDuckGo HTML`.
   - Cào đệ quy song song theo từng tầng BFS (`ThreadPoolExecutor`), hỗ trợ hậu phương `Crawl4AI` (`CRAWL4AI_BASE_URL`) và proxy egress (`HTTP_PROXY`/`HTTPS_PROXY`).
   - **Chặn SSRF triệt để:** Chỉ cho phép `http`/`https`, chặn IP nội bộ/loopback/cloud metadata (`169.254.169.254`) trên cả DNS lẫn HTTP redirect.
   - **Chống Indirect Prompt Injection:** Loại bỏ script/iframe/ký tự ẩn, bọc nội dung trong `<untrusted_web_content>`, gắn cờ tín hiệu injection và ghi audit log ngoài vùng (`AUDIT_LOG_PATH`).
2. **Thị giác "Mắt Thần" + Playwright cô lập ([webcrawler/playwright_eye.py](webcrawler/playwright_eye.py)):**
   - Phát hiện vùng UI không cần OpenCV (Pillow + NumPy fallback), vẽ **Set-of-Marks (SoM)** xuất **WebP**, gọi Ollama Vision với `keep_alive: 0` (tối ưu GPU 4GB VRAM).
   - Chụp web Playwright phiên dùng một lần (ephemeral), chặn WebRTC và chặn request tới IP nội bộ.
3. **Thu hoạch đa phương thức & Xuất Dataset nén ([webcrawler/multimodal_harvester.py](webcrawler/multimodal_harvester.py), [webcrawler/json_chunker.py](webcrawler/json_chunker.py)):**
   - Quét song song Text/HTML/PDF/Ảnh/Video (FFmpeg keyframe WebP, lọc trùng `dHash` Hamming `<= 4` **trước** khi gọi VLM, băm SHA-256 dạng streaming).
   - Xuất 5 tệp nén Gzip mức 9 (`chunks.json.gz`, `train_sharegpt.jsonl.gz`, `train_alpaca.jsonl.gz`, `train_chatml.jsonl.gz`, `train_vlm_multimodal.jsonl.gz`) — Unsloth & Hugging Face `datasets` đọc trực tiếp.
4. **Sandbox Docker đa tầng ([docker-compose.yml](docker-compose.yml)):**
   - `egress-gateway` + `searxng` + `crawl4ai` chạy non-root, `read_only: true`, `cap_drop: ALL`, `no-new-privileges`, mạng nội bộ `internal: true`.
5. **Lớp tự tịnh tiến Harness ([webcrawler/harness.py](webcrawler/harness.py)):**
   - Chu trình **Đo -> Đánh giá -> Biến dị có biên -> Thăng hạng đơn điệu / Tự rollback** qua `harness_state.json` & `harness_history.jsonl`.
   - Khóa cứng cổng bảo mật (SSRF + Prompt-Injection boundary + toàn vẹn `.gz`) trước mọi lần thăng hạng; tự động xếp lại thứ tự `provider_order` theo telemetry thực tế khi đặt `WEBCRAWLER_HARNESS_STATE`.
6. **Self-Agent chuyên Deep Research ([webcrawler/agent.py](webcrawler/agent.py)):**
   - Vòng tự trị có giới hạn **Lập kế hoạch → Cào song song → Phản biện & Cách ly Prompt Injection → Mở rộng truy vấn → Tổng hợp báo cáo `final_report.md` + xuất 5 tệp `.jsonl.gz`**.
   - Tự nối LLM chuẩn OpenAI (`LLM_BASE_URL`/`LLM_MODEL`) hoặc Ollama cục bộ (`OLLAMA_CHAT_MODEL`, `keep_alive=0`), kèm fallback heuristic chạy được 100% không cần API key.
7. **Tích hợp REA clean-room & Băm mã nguồn/spec ([webcrawler/rea_bridge.py](webcrawler/rea_bridge.py)):**
   - Kết nối máy chủ MCP `rea` (`npx -y rea-agents@latest mcp` trong [mcp.json](mcp.json)) cho phân tích hợp pháp/được cấp phép.
   - Bóc tách cấu trúc AST Python (class, hàm, docstring, import) + outline mã nguồn & báo cáo JSON/Markdown do REA xuất ra, lưu `code_symbols.json` + `rea_blueprint.json` và băm nhỏ thành 5 tệp `.json.gz`/`.jsonl.gz` (bỏ qua tệp nhị phân đóng, không vượt DRM).

## Cài đặt nhanh (1 lệnh)

```bash
pip install -e .                 # Lõi siêu nhẹ (~15MB: pillow + numpy)
# Hoặc cài thêm bộ mở rộng tùy chọn:
pip install -e ".[full]"         # Thêm BS4, OpenCV, Playwright, PyPDF
```

## Biên dịch nhị phân gốc (tùy chọn)

```bash
pip install -e ".[build]"
# Nuitka (hiệu năng C gốc, 1 file thực thi):
python -m nuitka --onefile --standalone -o webcrawler webcrawler/cli.py
# Hoặc PyInstaller:
pyinstaller --onefile --name webcrawler webcrawler/cli.py
```

## Sử dụng nhanh

```bash
# Kiểm tra môi trường
webcrawler doctor

# Chạy Self-Agent tự động nghiên cứu sâu đa vòng -> báo cáo có trích dẫn + dataset nén
webcrawler agent "so sánh kiến trúc Firecracker vs gVisor cho AI sandbox" --rounds 3 --out ./agent_out

# Bóc tách AST/symbol mã nguồn hoặc báo cáo REA (JSON/MD) -> băm nhỏ thành dataset .jsonl.gz
webcrawler rea ./authorized_repo_or_rea_export --out ./rea_dataset

# Chạy lớp tự tịnh tiến harness (tự tối ưu workers/chunk/dHash/provider_order, rollback nếu tụt điểm)
webcrawler harness --state ./harness_state.json --iterations 4
export WEBCRAWLER_HARNESS_STATE=./harness_state.json

# Deep research đa luồng + xuất thẳng dataset nén cho fine-tune
webcrawler research "local llm quantization" --depth 1 --max-pages 12 --workers 6 --out ./dataset_research

# Tra cứu / bóc tách đơn lẻ
webcrawler search "searxng json api" --max 5
webcrawler fetch https://example.com

# Phân tích ảnh Mắt Thần (SoM WebP)
webcrawler eye ./screen.png --som-out ./screen_som.webp

# Thu hoạch thư mục đa phương thức -> 5 file .jsonl.gz
webcrawler harvest ./raw_data --out ./dataset_gz --chunk-size 800 --overlap 120

# Chạy cụm sandbox cô lập (SearXNG + Crawl4AI + Egress Gateway)
docker compose up -d

# Chạy kiểm thử end-to-end
python3 tests/test_end_to_end.py
```

## Tích hợp MCP (Claude Code / Cursor / Gemini CLI / Antigravity)

Gắn [mcp.json](mcp.json) hoặc chạy trực tiếp `webcrawler-mcp` (10 công cụ JSON-RPC 2.0 qua stdio).
