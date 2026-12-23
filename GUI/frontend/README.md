# PRISM frontend

React + TypeScript + Vite interface for the [PRISM backend](../../README.md).

```powershell
npm install
npm run dev       # development server
npm run build     # type-check and build into dist/
npm run lint
```

The app calls the backend at `http://127.0.0.1:8000`. To use another address, copy `.env.example` to `.env` and
change `VITE_API_BASE`.

| File | Contents |
| :--- | :--- |
| `src/App.tsx` | Studio and comparison tabs, XAI panel |
| `src/AgentTab.tsx` | Gemini agent tab |
| `src/modelConfig.ts` | The models shown, their inputs and their XAI methods. A model added to the backend must also be added here |
