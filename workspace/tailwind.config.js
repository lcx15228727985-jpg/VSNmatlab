/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{vue,js,ts,jsx,tsx}",
  ],
  darkMode: 'class',
  theme: {
    extend: {
      colors: {
        // Dark Industrial Theme
        'aurora-black': '#0D1117',
        'surface': '#161B22',
        'border': '#30363D',
        'tech-blue': '#2F81F7',
        'sota-green': '#238636',
      },
      fontFamily: {
        'mono': ['JetBrains Mono', 'Menlo', 'Consolas', 'monospace'],
        'sans': ['Inter', 'system-ui', '-apple-system', 'sans-serif'],
      },
    },
  },
  plugins: [],
}
