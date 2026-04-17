<script setup lang="ts">
// Mock data for demonstration
const referenceText = '绿是阳春烟景大块文章的底色'
const predictedText = '绿是阳春烟景<span class="text-red-500 line-through">大块</span><span class="text-green-500">大概</span>文章的底色'

// Real-time metrics
const cer = ref('25.4%')
const rtf = ref('1.2x')

import { ref } from 'vue'
</script>

<template>
  <div class="h-full flex flex-col gap-3">
    <!-- Terminal -->
    <div class="flex-1 flex flex-col rounded-lg bg-black border border-border overflow-hidden">
      <!-- Terminal Header -->
      <div class="px-4 py-2 bg-surface border-b border-border flex items-center justify-between">
        <div class="flex items-center gap-2">
          <span class="text-xs font-medium text-gray-400">DiffTextTerminal</span>
          <span class="px-1.5 py-0.5 text-[10px] bg-green-900/50 text-green-400 rounded">LIVE</span>
        </div>
        <div class="flex items-center gap-1">
          <div class="w-2 h-2 rounded-full bg-red-500"></div>
          <div class="w-2 h-2 rounded-full bg-yellow-500"></div>
          <div class="w-2 h-2 rounded-full bg-green-500"></div>
        </div>
      </div>

      <!-- Terminal Content -->
      <div class="flex-1 p-4 font-mono text-sm leading-relaxed overflow-auto">
        <!-- Reference Text -->
        <div class="mb-4">
          <div class="text-xs text-gray-500 mb-1">Reference (标准文本):</div>
          <div class="text-gray-300">{{ referenceText }}</div>
        </div>

        <!-- Predicted Text with Diff -->
        <div class="mb-4">
          <div class="text-xs text-gray-500 mb-1">Predicted (算法输出):</div>
          <div class="text-gray-100" v-html="predictedText"></div>
        </div>

        <!-- Legend -->
        <div class="pt-2 border-t border-border/50 text-xs text-gray-500 flex gap-4">
          <span><span class="text-red-500 line-through">删除</span> = 错误字符</span>
          <span><span class="text-green-500">修正</span> = 替换字符</span>
        </div>
      </div>
    </div>

    <!-- Metrics Panel -->
    <div class="grid grid-cols-2 gap-3">
      <!-- CER -->
      <div class="p-4 rounded-lg bg-surface border border-border">
        <div class="text-xs text-gray-500 uppercase tracking-wider mb-1">CER</div>
        <div class="text-2xl font-semibold metric-value text-orange-400">
          {{ cer }}
        </div>
        <div class="text-xs text-gray-500 mt-1">字符错误率</div>
      </div>

      <!-- RTF -->
      <div class="p-4 rounded-lg bg-surface border border-border">
        <div class="text-xs text-gray-500 uppercase tracking-wider mb-1">RTF</div>
        <div class="text-2xl font-semibold metric-value text-cyan-400">
          {{ rtf }}
        </div>
        <div class="text-xs text-gray-500 mt-1">实时因子</div>
      </div>
    </div>
  </div>
</template>
