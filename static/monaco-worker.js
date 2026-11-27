// Same-origin shim: browsers refuse to start a worker straight from another origin (the CDN).
const MONACO = 'https://cdnjs.cloudflare.com/ajax/libs/monaco-editor/0.52.2/min';
self.MonacoEnvironment = { baseUrl: `${MONACO}/` };
importScripts(`${MONACO}/vs/base/worker/workerMain.js`);
