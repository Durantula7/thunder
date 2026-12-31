import { createHash } from 'node:crypto'
import { defineConfig, type Plugin } from 'vite'
import vue from '@vitejs/plugin-vue'

// Keep stable paths for offline use, and give the HTTP entry a shared JS/CSS revision.
function boardVersion(): Plugin {
  return {
    name: 'board-version',
    enforce: 'post',
    generateBundle(_, bundle) {
      const js = bundle['board.js']
      const css = bundle['board.css']
      if (js?.type !== 'chunk' || css?.type !== 'asset') this.error('缺少大屏脚本或样式')
      const version = createHash('sha256').update(js.code).update(css.source).digest('hex').slice(0, 12)
      this.emitFile({ type: 'asset', fileName: 'version.json', source: JSON.stringify({ version }) })
    },
  }
}

export default defineConfig({
  plugins: [vue(), boardVersion()],
  define: { 'process.env.NODE_ENV': JSON.stringify('production') },
  build: {
    outDir: 'assets',
    emptyOutDir: true,
    lib: {
      entry: 'src/main.ts',
      name: 'ThunderBoard',
      formats: ['iife'],
      fileName: () => 'board.js',
      cssFileName: 'board',
    },
    rollupOptions: { output: { inlineDynamicImports: true } },
  },
})
