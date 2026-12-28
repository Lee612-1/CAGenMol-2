import "./styles.css";
import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import {Preferences} from "./i18n";
import "./themes.css";
import "./brand.css";
import "./studio/workspace.css";
import "./v2.css";

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <Preferences><App /></Preferences>
  </React.StrictMode>,
);
