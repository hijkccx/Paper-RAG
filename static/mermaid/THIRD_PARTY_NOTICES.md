# Third-Party Notices — 本地 Mermaid 渲染资源

本目录包含 Paper-RAG 前端流程图渲染所需的第三方静态资源。运行时**不访问任何 CDN / 网络**，
bundle 由 `src/diagram_renderer.py` 读取后内联进 Streamlit 组件 iframe 的 HTML 中。

## Mermaid

| 项目 | 值 |
| --- | --- |
| 包名 | `mermaid` |
| 固定版本 | `11.12.0` |
| 许可证 | MIT（全文见同目录 `LICENSE`） |
| 来源 URL（tarball） | <https://registry.npmjs.org/mermaid/-/mermaid-11.12.0.tgz> |
| 包页面 | <https://www.npmjs.com/package/mermaid/v/11.12.0> |
| 上游仓库 | <https://github.com/mermaid-js/mermaid> |
| 获取方式 | `npm pack mermaid@11.12.0`（npm registry，缓存指向项目 `.cache/npm-mermaid`） |
| 选用文件 | tarball 内 `package/dist/mermaid.min.js`（浏览器 IIFE 压缩构建，加载后设置 `globalThis["mermaid"]`） |
| 本地文件 | `mermaid-11.12.0.min.js`（仅重命名，**内容未做任何改动**） |
| 文件大小 | 2,748,992 字节 |
| 版本标记 | bundle 内含 `version:"11.12.0"`；文件末尾为 `globalThis["mermaid"] = globalThis.__esbuild_esm_mermaid_nm["mermaid"].default;` |
| tarball SHA1（npm shasum） | `8e394b6214e33cb52f6e8ad9eb1fd94c67ee5638` |
| tarball SHA256 | `93492e4d609be83653a41c435f4cbd7e74419f7fa6b4fc90a8c983195f64af82` |
| bundle SHA256 | `07e37dfa97b337ccc85365d57eddf99b9706f09db3b59b260d0333b23b343c4b` |
| LICENSE SHA256 | `ec9fb67dcb25eccc416ed56e1aab819222c805a2a4bfe4cb19e7556bf2ffde80` |

内联安全性核查（针对该固定版本 bundle 原文）：

- `</script`（不区分大小写）出现次数：**0**
- `<script`（不区分大小写）出现次数：**0**
- `<!--` 出现次数：3（均位于字符串字面量或非 Unicode 正则字面量中；由于不存在
  `<script` / `</script` 序列，不会触发 HTML 脚本解析的 escaped/double-escaped 状态问题）
- `src/diagram_renderer.py` 在内联前仍会防御性地把 `</script` 替换为 `<\/script`
  （对本 bundle 为无操作），并对 Mermaid 源码做 JSON `\u003c` 等转义，源码永不拼接进 JS/HTML。

## bundle 内包含的其他第三方组件

`mermaid.min.js` 为自包含构建，内联了 Mermaid 的运行时依赖。文件头部/内部保留了上游
`@license` 注释（esbuild legal comments），主要包括：

| 组件 | 许可证 | 说明 |
| --- | --- | --- |
| DOMPurify 3.2.6 | Apache-2.0 OR MPL-2.0 | `(c) Cure53 and other contributors`，注释见 bundle 内 `@license DOMPurify` |
| js-yaml 4.1.0 | MIT | 注释见 bundle 内 `@license MIT` |
| d3 7.x | ISC | 图形绘制 |
| dagre-d3-es 7.0.11 / dagre | MIT | 有向图布局 |
| cytoscape、cytoscape-fcose、cytoscape-cose-bilkent | MIT | 部分图类型布局（flowchart 不使用） |
| katex | MIT | 数学公式（本项目未启用） |
| khroma、lodash-es、marked、roughjs、stylis、dayjs、ts-dedent、uuid、@braintree/sanitize-url、@iconify/utils、@mermaid-js/parser | MIT（marked 为 MIT，stylis 为 MIT，roughjs 为 MIT） | 工具/解析依赖 |
| Promises/A+ thenable polyfill | MIT | `(c) 2013-2014 Ralf S. Engelschall`，注释保留于 bundle |
| jQuery 事件模型衍生代码 | MIT | 注释保留于 bundle（jquery.org/license） |
| Bezier curve function generator | MIT | `(c) Gaetan Renaudeau`，注释保留于 bundle |
| Runge-Kutta spring physics（改编自 Framer.js） | MIT | `(c) Koen Bok`，注释保留于 bundle |

以上组件的版权与许可声明随压缩文件一并分发（bundle 内保留的 `/*! ... */` 注释即为其
许可声明）；各组件完整许可证文本见其上游仓库。本目录未对任何第三方代码做修改。

## 维护说明

- 升级 Mermaid 版本时：重新 `npm pack mermaid@<新版本>`，核对 `dist/mermaid.min.js`
  的 `globalThis["mermaid"]` 导出与 `</script` / `<script` 计数，更新本文件的版本、
  来源与 SHA256，并同步更新 `src/diagram_renderer.py` 的 `MERMAID_VERSION` 与测试。
- 校验命令（PowerShell）：
  `Get-FileHash static\mermaid\mermaid-11.12.0.min.js -Algorithm SHA256`