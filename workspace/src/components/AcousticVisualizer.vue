<script setup lang="ts">
import { ref, onMounted, onUnmounted } from 'vue'

// Refs for DOM containers
const inputContainer = ref<HTMLElement | null>(null)
const outputContainer = ref<HTMLElement | null>(null)

// Skeleton loading state
const isLoading = ref(true)

// Initialize after mount
onMounted(() => {
  setTimeout(() => {
    isLoading.value = false
  }, 1500)
})

onUnmounted(() => {
  // Cleanup if needed
})
</script>

<template>
  <div class="h-full flex flex-col gap-3">
    <!-- Input Section -->
    <div class="flex-1 flex flex-col rounded-lg bg-surface border border-border overflow-hidden">
      <!-- Header -->
      <div class="px-4 py-2 bg-aurora-black/50 border-b border-border flex items-center gap-2">
        <span class="w-2 h-2 rounded-full bg-orange-500"></span>
        <span class="text-sm font-medium text-orange-400">Input: Noisy Source</span>
      </div>

      <!-- Waveform Container -->
      <div class="flex-1 relative">
        <!-- Skeleton -->
        <div
          v-if="isLoading"
          class="absolute inset-0 flex items-center justify-center bg-surface"
        >
          <div class="flex flex-col items-center gap-3">
            <div class="w-16 h-16 border-2 border-dashed border-border rounded-lg animate-pulse"></div>
            <p class="text-sm text-gray-500 animate-pulse">等待音频流加载...</p>
          </div>
        </div>
        <!-- Placeholder when loaded -->
        <div
          v-else
          ref="inputContainer"
          class="w-full h-full flex items-center justify-center bg-gradient-to-b from-surface to-aurora-black"
        >
          <div class="text-center">
            <div class="flex items-end justify-center gap-0.5 h-24">
              <div v-for="i in 40" :key="i"
                class="w-1 bg-orange-500/60 rounded-t"
                :style="{ height: Math.random() * 80 + 20 + 'px' }"
              ></div>
            </div>
            <p class="text-xs text-gray-600 mt-3">波形可视化区域</p>
          </div>
        </div>
      </div>
    </div>

    <!-- Output Section -->
    <div class="flex-1 flex flex-col rounded-lg bg-surface border border-border overflow-hidden">
      <!-- Header -->
      <div class="px-4 py-2 bg-aurora-black/50 border-b border-border flex items-center gap-2">
        <span class="w-2 h-2 rounded-full bg-cyan-500"></span>
        <span class="text-sm font-medium text-cyan-400">Output: Processed Audio</span>
      </div>

      <!-- Waveform Container -->
      <div class="flex-1 relative">
        <!-- Skeleton -->
        <div
          v-if="isLoading"
          class="absolute inset-0 flex items-center justify-center bg-surface"
        >
          <div class="flex flex-col items-center gap-3">
            <div class="w-16 h-16 border-2 border-dashed border-border rounded-lg animate-pulse"></div>
            <p class="text-sm text-gray-500 animate-pulse">等待音频流加载...</p>
          </div>
        </div>
        <!-- Placeholder when loaded -->
        <div
          v-else
          ref="outputContainer"
          class="w-full h-full flex items-center justify-center bg-gradient-to-b from-surface to-aurora-black"
        >
          <div class="text-center">
            <div class="flex items-end justify-center gap-0.5 h-24">
              <div v-for="i in 40" :key="i"
                class="w-1 bg-cyan-500/60 rounded-t"
                :style="{ height: Math.random() * 60 + 30 + 'px' }"
              ></div>
            </div>
            <p class="text-xs text-gray-600 mt-3">波形可视化区域</p>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>
