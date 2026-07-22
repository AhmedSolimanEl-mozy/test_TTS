# How to Bypass RDP Microphone Issues for Web Development

When developing speech-to-text applications on a remote Windows Server via RDP, you will often find that the microphone does not get forwarded correctly (Windows Server blocks audio recording redirection by default unless specific Remote Desktop roles and group policies are enforced). 

Furthermore, even if you try to access the Flask web application via the workstation's local network IP address, modern web browsers (Chrome/Firefox/Edge) will **block microphone access** because the connection is not secured via HTTPS.

To easily bypass both of these issues without changing server configurations, you can use a free SSH tunnel to expose your WSL web server securely over HTTPS.

## The Solution: SSH Tunneling via localhost.run

By creating a reverse SSH tunnel directly out of your WSL environment, you get a temporary, public HTTPS URL. When you open this URL on your local laptop, your browser will natively allow microphone access, and the audio is securely tunneled directly to the Flask app running in WSL on the server!

### Step-by-Step Instructions

1. Start your Flask application in your WSL terminal as usual:
   ```bash
   python app.py
   ```
   *(The app will listen on `0.0.0.0:5000` or `127.0.0.1:5000`)*

2. Open a **second, new WSL terminal tab** on the workstation.

3. Run the following command to create the tunnel:
   ```bash
   ssh -R 80:localhost:5000 nokey@localhost.run
   ```

4. The first time you run this, it may ask you to confirm the server fingerprint. Type `yes` and press Enter.

5. The terminal will output a public URL that looks something like this:
   `https://<random-characters>.lhr.life` (or `.localhost.run`)

6. **Copy that `https://...` link** and open it in the web browser on your **local laptop** (the machine you are physically sitting at, e.g., your Ubuntu laptop).

7. When the page loads, click "Start Recording." Because the connection is HTTPS, your browser will prompt you for microphone permissions and the audio will be successfully captured and sent to the server!

### Note on Security and Expiration
- The URL provided by `localhost.run` is temporary. It will expire when you close the SSH terminal or if the connection drops.
- Anyone with the URL can access your Flask application while the tunnel is open, so close the SSH terminal (press `Ctrl+C`) when you are done testing.
