import { defineConfig } from 'vitepress'
import type MarkdownIt from 'markdown-it'

// ```filename.py → ```python [filename.py]
function transformPythonFences(md: MarkdownIt) {
    const original = md.renderer.rules.fence ?? ((tokens, idx, options, _env, self) => self.renderToken(tokens, idx, options))
    md.renderer.rules.fence = (tokens, idx, options, env, self) => {
        const token = tokens[idx]
        const info = token.info.trim()
        if (/^[a-zA-Z0-9_]+\.py$/.test(info)) {
            token.info = `python [${info}]`
        }
        return original(tokens, idx, options, env, self)
    }
}

// ```mermaid → MermaidDiagram コンポーネントでクライアント描画
function transformMermaidFences(md: MarkdownIt) {
    const original = md.renderer.rules.fence ?? ((tokens, idx, options, _env, self) => self.renderToken(tokens, idx, options))
    md.renderer.rules.fence = (tokens, idx, options, env, self) => {
        const token = tokens[idx]
        const info = token.info.trim()
        if (info === 'mermaid') {
            const codeBase64 = Buffer.from(token.content, 'utf8').toString('base64')
            return `<MermaidDiagram code-base64="${codeBase64}" />`
        }
        return original(tokens, idx, options, env, self)
    }
}

// ```quiz → Quiz コンポーネントでクリック即正誤判定
// 問題文・レベルは Markdown の見出し（###）側で書く。フェンスは選択肢と解説のみ。
// フォーマット:
//   - 選択肢1
//     R: 選択肢1がなぜ不正解か
//   - [x]選択肢2  (正解)
//     R: 選択肢2がなぜ正解か
//   - 選択肢3
//     R: 選択肢3がなぜ不正解か
//   A: 解説文
//   S: /series/02#見出しslug
function transformQuizFences(md: MarkdownIt) {
    const original = md.renderer.rules.fence ?? ((tokens, idx, options, _env, self) => self.renderToken(tokens, idx, options))
    md.renderer.rules.fence = (tokens, idx, options, env, self) => {
        const token = tokens[idx]
        const info = token.info.trim()
        if (info === 'quiz') {
            const lines = token.content.split('\n')
            let answer = -1
            const choices: string[] = []
            const reasons: string[] = []
            let explanation = ''
            const sources: string[] = []
            for (const raw of lines) {
                const line = raw.trim()
                if (!line) continue
                if (line.startsWith('A:')) {
                    if (explanation) {
                        throw new Error(`quizの解説が複数あります: ${env.relativePath ?? 'unknown'}`)
                    }
                    explanation = md.renderInline(line.slice('A:'.length).trim()).trim()
                } else if (line.startsWith('S:')) {
                    const source = line.slice('S:'.length).trim()
                    if (!/^\/series\/[^\s#]+#[^\s#]+$/.test(source)) {
                        throw new Error(`quizの本文リンクは /series/ファイル#見出しslug 形式にしてください: ${env.relativePath ?? 'unknown'}`)
                    }
                    if (!sources.includes(source)) sources.push(source)
                } else if (line.startsWith('R:')) {
                    if (choices.length === 0 || reasons.length === choices.length) {
                        throw new Error(`quizのR:は選択肢の直後に書いてください: ${env.relativePath ?? 'unknown'}`)
                    }
                    const reason = md.renderInline(line.slice('R:'.length).trim()).trim()
                    if (!reason) {
                        throw new Error(`quizのR:が空です: ${env.relativePath ?? 'unknown'}`)
                    }
                    reasons.push(reason)
                } else if (line.startsWith('-')) {
                    if (reasons.length !== choices.length) {
                        throw new Error(`quizの選択肢にはR:が必要です: ${env.relativePath ?? 'unknown'}`)
                    }
                    const body = line.slice(1).trim()
                    const isCorrect = body.startsWith('[x]')
                    if (isCorrect) {
                        if (answer !== -1) {
                            throw new Error(`quizの正解は1つだけ指定してください: ${env.relativePath ?? 'unknown'}`)
                        }
                        answer = choices.length
                    }
                    const choice = isCorrect ? body.slice(3).trim() : body
                    if (!choice) {
                        throw new Error(`quizの選択肢が空です: ${env.relativePath ?? 'unknown'}`)
                    }
                    choices.push(md.renderInline(choice).trim())
                }
            }
            if (choices.length < 3 || choices.length > 5) {
                throw new Error(`quizの選択肢は3〜5個にしてください: ${env.relativePath ?? 'unknown'}`)
            }
            if (answer === -1) {
                throw new Error(`quizの正解を[x]で1つ指定してください: ${env.relativePath ?? 'unknown'}`)
            }
            if (reasons.length !== choices.length) {
                throw new Error(`quizの選択肢にはR:が必要です: ${env.relativePath ?? 'unknown'}`)
            }
            if (!explanation) {
                throw new Error(`quizの解説がありません: ${env.relativePath ?? 'unknown'}`)
            }
            if (sources.length === 0) {
                throw new Error(`quizの本文リンクS:が少なくとも1つ必要です: ${env.relativePath ?? 'unknown'}`)
            }
            const data = { choices, reasons, answer, explanation, sources }
            const dataBase64 = Buffer.from(JSON.stringify(data), 'utf8').toString('base64')
            return `<Quiz data-base64="${dataBase64}" />`
        }
        return original(tokens, idx, options, env, self)
    }
}

// <details>\n<summary>label</summary> → <details v-pre> で Vue 補間を無効化
function transformDetails(md: MarkdownIt) {
    md.core.ruler.push('details_to_vitepress', (state) => {
        const tokens = state.tokens
        for (let i = 0; i < tokens.length; i++) {
            const t = tokens[i]
            if (t.type !== 'html_block') continue
            t.content = t.content
                .replace(/<details>\n<summary>/g, '<details v-pre>\n<summary>')
        }
    })
}

// src="filename.ext" (相対パス) → src="/series/filename.ext"
function transformImagePaths(md: MarkdownIt) {
    md.core.ruler.push('image_paths', (state) => {
        for (const t of state.tokens) {
            if (t.type === 'html_block') {
                t.content = t.content.replace(
                    /src="(?!\/|https?:\/\/)([^"]+\.(svg|png|jpg|jpeg|gif|webp))"/gi,
                    'src="/series/$1"',
                )
            }
        }
    })
}

// keywords.md / references.md に aside: false frontmatter を付与
function injectFrontmatter(md: MarkdownIt) {
    md.core.ruler.push('inject_frontmatter', (state) => {
        const file = (state.env as { relativePath?: string }).relativePath ?? ''
        if (file !== 'series/keywords.md' && file !== 'series/references.md' && file !== 'series/quizzes.md') return
        if (state.env && !(state.env as Record<string, unknown>).frontmatter) {
            ;(state.env as Record<string, unknown>).frontmatter = { aside: false }
        }
    })
}

// MathJaxが生成するSVG/MathMLをVueのハイドレーション対象から除外。
// 出典: https://github.com/vuejs/vitepress/blob/c9b89282f3573998cfc4103bbddbd73d2529cb66/src/node/markdown/markdown.ts#L326-L343
// VitePress 2では本体に同じ対策が入っているため、移行後にこの関数と呼び出しを削除できる。
function protectMathFromVue(md: MarkdownIt) {
    const inline = md.renderer.rules.math_inline
    if (inline) {
        md.renderer.rules.math_inline = function (...args) {
            return inline
                .apply(this, args)
                .replace(/^<mjx-container /, '<mjx-container v-pre ')
        }
    }

    const block = md.renderer.rules.math_block
    if (block) {
        md.renderer.rules.math_block = function (...args) {
            return block
                .apply(this, args)
                .replace(/^<mjx-container /, '<mjx-container v-pre ')
        }
    }
}

// VitePressの既定slugify（NFKD+U+0300-U+036F結合文字除去）は、濁点・半濁点付き仮名の
// 結合濁点・半濁点（U+3099/U+309A）を除去せず分解形のままでアンカー化する。
// クイズのS:リンク検証（site/scripts/check_quiz.mjs の slugifyHeading）と同じ規則で
// NFC再合成まで行い、見出しを合成済み（見た目そのまま）の文字列でリンクできるように揃える。
function slugifyHeading(text: string): string {
    const rControl = /[\u0000-\u001f]/g
    const rSpecial = /[\s~`!@#$%^&*()\-_+=[\]{}|\\;:"'“”‘’<>,.?/]+/g
    const rCombining = /[\u0300-\u036F]/g
    return text
        .normalize('NFKD')
        .replace(rCombining, '')
        // NFKDは濁点・半濁点付き仮名を基底文字+結合濁点・半濁点（U+3099/U+309A）に分解するが、
        // これらはrCombiningの範囲（U+0300-U+036F）外のため、ここでNFCにより合成済み仮名へ戻す。
        // ラテン文字のアクセント（U+0300-U+036F）は既に除去済みなので再合成されない（é→eのまま）。
        .normalize('NFC')
        .replace(rControl, '')
        .replace(rSpecial, '-')
        .replace(/-{2,}/g, '-')
        .replace(/^-+|-+$/g, '')
        .replace(/^(\d)/, '_$1')
        .toLowerCase()
}

export default defineConfig({
    title: '情報幾何学とAI',
    description: 'AIの表現空間設計を「幾何学」という言語で読み解く全15回の講義',
    lang: 'ja',

    head: [
        ['link', { rel: 'icon', type: 'image/svg+xml', href: '/favicon.svg' }],
    ],

    srcDir: '.',
    outDir: '.vitepress/dist',
    cleanUrls: true,
    sitemap: {
        hostname: 'https://geometry-of-ai.hayashibe.jp',
    },

    vite: {
        server: {
            allowedHosts: true,
        },
    },

    markdown: {
        math: true,
        anchor: {
            slugify: slugifyHeading,
        },
        config: (md) => {
            transformMermaidFences(md)
            transformQuizFences(md)
            transformPythonFences(md)
            transformDetails(md)
            transformImagePaths(md)
            injectFrontmatter(md)
            protectMathFromVue(md)
        },
    },

    themeConfig: {
        nav: [],

        sidebar: [
            {
                text: '',
                items: [
                    { text: 'はじめに', link: '/series/intro' },
                    { text: '全ページ目次', link: '/series/toc' },
                    { text: 'キーワード集', link: '/series/keywords' },
                    { text: '理解度チェック', link: '/series/quizzes' },
                    { text: '参考文献', link: '/series/references' },
                ],
            },
            {
                text: '第0部 準備と地図',
                items: [
                    {
                        text: '',
                        items: [
                            { text: '#0 幾何学という言語', link: '/series/00' },
                        ],
                    },
                ],
            },
            {
                text: '第1部 平坦な世界の限界',
                items: [
                    {
                        text: '',
                        items: [
                            { text: '#1 かつての地図', link: '/series/01' },
                            { text: '#2 ノルムの曖昧さ', link: '/series/02' },
                            { text: '#3 プラネタリウムの建設', link: '/series/03' },
                        ],
                    },
                ],
            },
            {
                text: '第2部 空間の見方を広げる',
                items: [
                    {
                        text: '',
                        items: [
                            { text: '#4 分類を確率で読む', link: '/series/04' },
                            { text: '#5 分類を境界で読む', link: '/series/05' },
                            { text: '#6 Transformerという測量士', link: '/series/06' },
                            { text: '#7 点から分布へ', link: '/series/07' },
                        ],
                    },
                ],
            },
            {
                text: '第3部 時間とダイナミクス',
                items: [
                    {
                        text: '',
                        items: [
                            { text: '#8 時間の発見', link: '/series/08' },
                            { text: '#9 拡散と凝縮', link: '/series/09' },
                            { text: '#10 思考の連鎖', link: '/series/10' },
                        ],
                    },
                ],
            },
            {
                text: '第4部 マルチモーダルと拡張幾何学',
                items: [
                    {
                        text: '',
                        items: [
                            { text: '#11 異なる空間をつなぐ', link: '/series/11' },
                            { text: '#12 双曲幾何学', link: '/series/12' },
                        ],
                    },
                ],
            },
            {
                text: '第5部 未来と哲学',
                items: [
                    {
                        text: '',
                        items: [
                            { text: '#13 高次元の奇妙な性質', link: '/series/13' },
                            { text: '#14 トポロジーという顕微鏡', link: '/series/14' },
                            { text: '#15 次の空間を設計する', link: '/series/15' },
                        ],
                    },
                ],
            },
            {
                text: 'Appendix',
                items: [
                    {
                        text: '',
                        items: [
                            { text: 'A1 量子化の幾何学', link: '/series/appendix.1' },
                            { text: 'A2 多様体の純度問題', link: '/series/appendix.2' },
                            { text: 'A3 動的剪定の幾何学', link: '/series/appendix.3' },
                            { text: 'A4 空間の「物差し」再考', link: '/series/appendix.4' },
                            { text: 'A5 情報幾何学における双対構造', link: '/series/appendix.5' },
                            { text: 'A6 特異点の幾何学', link: '/series/appendix.6' },
                            { text: 'A7 推論高速化の幾何学', link: '/series/appendix.7' },
                        ],
                    },
                ],
            },
        ],

        socialLinks: [
            { icon: 'github', link: 'https://github.com/shirayu/geometry-of-ai' },
        ],

        search: {
            provider: 'local',
        },

        outline: {
            level: [2, 3],
            label: '目次',
        },

        docFooter: {
            prev: '前へ',
            next: '次へ',
        },
    },
})
