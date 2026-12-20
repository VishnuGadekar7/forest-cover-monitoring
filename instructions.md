## Getting started with Forest Change Detection application

## Prerequisites



1. Python: 3.11 recommended (3.13+ do not work properly)  
2. Node.js: 18.x or higher (LTS recommended)



## Step 1 \- Start the backend



Open a terminal in application/ folder and run:

cd backend

python \-m venv .venv

.\\.venv\\Scripts\\Activate.ps1

pip install \-r requirements.txt

.\\start.bat



If start.bat is missing, use below command to start the uvicorn server-

uvicorn app.main:app \--port 8000

The server will take few minutes to warm up models and fetch latest news cache.



## Step 2 \- Start the frontend



Open a **second** terminal and run:

cd frontend

npm install

npm run dev



Open the URL \`http\://localhost:3000\` in your browser



## Step 3 \- Test



Open the frontend by visiting \`http\://localhost:3000\` in your browser.

Click on Start Monitoring button.

There are 3 tabs: Manual Upload, Automated Ingestion and Forest \+ Snow.

You can choose the automated ingestion tab to specify Latitude, Longitude coordinates or select bounding box directly on the map.

Otherwise, you can upload  T1 and T2 Sentinel-2 satellite images (4 band) by choosing Manual Upload or Forest \+ Snow tabs.

Choose a model (UNet++ Attention recommended) and click detect.

You will be redirected to result page that shows input previews, predicted masks, and the change map.



\- Advanced settings: options for contrast stretch, percentile clip, ESA offset fix, NDVI veto, snow\&cloud detection, band order



## Troubleshooting



1.Problem: Predictions look random

Fix: No trained weights in backend/weights/ folder. Make sure the checkpoint weights (.pth or .h5) are present there matching the selected model.

2.Problem: Port 8000 / 3000 already in use

Fix: Kill the existing process or change \--port in backend/start.bat

3.Problem: npm run dev fails

Fix: Run “npm install” first in frontend/

4.Problem: uvicorn not found

Fix: Activate virtual env “.venv” first or \`pip install \-r backend/requirements.txt\`.

5.Problem: CORS error from frontend

Fix: Backend CORS allows localhost:3000 and localhost:3001. Ensure you opened the frontend on one of those ports.



## Ports and URLs



\| Service \| URL \|

\|---------\|-----\|

\| Backend API \| http\://localhost:8000 \|

\| Backend health \| http\://localhost:8000/health \|

\| Frontend \| http\://localhost:3000 \|



## Stopping the application

Stop each frontend & backend server with \`Ctrl+C\` in its terminal.



