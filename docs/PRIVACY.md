# Privacy

- Camera frames are processed in the browser and discarded. They are never uploaded or saved.
- There is no server, account, cookie or analytics.
- The page only loads files from its own address. A content security policy tells the browser to
  block connections anywhere else, and a browser test fails if any request is made after loading.
- Face points and head pose are used to place hair. They are kept only for the current frame, apart
  from a short smoothing history that is cleared when the face leaves the picture. The app does not
  identify people or infer gender, age or ethnicity.
- MediaPipe, the face tracking library, normally sends usage statistics to Google. That code is
  removed when the page is built, and the build fails if it comes back.
- Speed check results stay on the page unless you copy them.

GitHub Pages hosts the files and, like any web host, can see the visitor's IP address.
