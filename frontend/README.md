# Student Performance AI - Frontend

Premium editorial web experience for student performance prediction.

## Tech Stack

- **React 18** + TypeScript
- **Vite** - Build tool
- **Tailwind CSS** - Styling with custom design tokens
- **Framer Motion** - Animations
- **Axios** - API client

## Design System

### Colors
- Cream: `#F3EEE3` (Primary background)
- Ink Black: `#111111` (Text, borders)
- Burnt Orange: `#D9541E` (Primary CTA only)

### Typography
- Display: Cabinet Grotesk / Inter
- Serif: Crimson Pro (italic for emphasis)
- Body: Inter

## Development

### Prerequisites
- Node.js 18+ 
- npm 9+
- Running FastAPI backend on port 8000

### Install
```bash
npm install
```

### Run Development Server
```bash
npm run dev
```

Frontend runs on http://localhost:5173

### Build for Production
```bash
npm run build
```

### Preview Production Build
```bash
npm run preview
```

## API Integration

Backend URL configured in `.env`:
```
VITE_API_BASE_URL=http://localhost:8000
```

Endpoints used:
- `GET /health` - API health check
- `GET /models` - List available models
- `POST /predict` - Submit prediction request

## Project Structure

```
src/
├── api/
│   └── client.ts          # API client and types
├── components/
│   ├── Hero.tsx           # Hero section
│   ├── Navigation.tsx     # Top nav
│   ├── PredictionForm.tsx # Interactive form
│   └── ...
├── App.tsx                # Main app
├── main.tsx               # Entry point
└── index.css              # Tailwind + global styles
```

## Motion Philosophy

- Respect `prefers-reduced-motion`
- Purposeful animations only
- 60fps or don't animate
- Scroll-triggered reveals
- Subtle hover states

## Browser Support

- Chrome/Edge 90+
- Firefox 88+
- Safari 14+
