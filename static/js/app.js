/**
 * NutriScan — Real-time AI Calorie Detector
 * Frontend logic: webcam capture, socket communication, UI rendering
 */

(function () {
    "use strict";

    // ── DOM Elements ─────────────────────────────────────────
    const $ = (sel) => document.querySelector(sel);
    const video = $("#webcamFeed");
    const canvas = $("#captureCanvas");
    const ctx = canvas.getContext("2d");
    const captureBtn = $("#captureBtn");
    const autoDetectBtn = $("#autoDetectBtn");
    const scanOverlay = $("#scanOverlay");
    const cameraStatus = $("#cameraStatus");
    const connectionStatus = $("#connectionStatus");
    const statusDot = connectionStatus.querySelector(".status-dot");
    const statusText = connectionStatus.querySelector(".status-text");

    // Result panels
    const emptyState = $("#emptyState");
    const loadingState = $("#loadingState");
    const resultDisplay = $("#resultDisplay");
    const errorState = $("#errorState");
    const errorMessage = $("#errorMessage");
    const noDetectState = $("#noDetectState");
    const noDetectMessage = $("#noDetectMessage");
    const retryBtn = $("#retryBtn");

    // Upload
    const uploadBtn = $("#uploadBtn");
    const fileInput = $("#fileInput");
    const uploadPreview = $("#uploadPreview");

    // Confirm controls
    const confirmControls = $("#confirmControls");
    const confirmBtn = $("#confirmBtn");
    const retakeBtn = $("#retakeBtn");

    // History
    const historyPanel = $("#historyPanel");
    const historyList = $("#historyList");
    const clearHistoryBtn = $("#clearHistoryBtn");
    const totalCaloriesEl = $("#totalCalories");

    // ── State ────────────────────────────────────────────────
    let socket = null;
    let cameraReady = false;
    let isDetecting = false;
    let autoScanInterval = null;
    let scanHistory = [];
    let totalCalories = 0;
    let cooldownUntil = 0;       // timestamp when cooldown expires
    let cooldownTimer = null;    // interval for countdown display
    let localNutritionDB = null; // cached database for interactive corrections
    let stagedImage = null;      // image waiting for user confirmation
    let lastSentImage = null;    // last image sent (for retries)

    const COOLDOWN_SECS = 12;    // match server-side MIN_REQUEST_INTERVAL
    const MAX_SEND_SIZE = 512;    // max image dimension sent to server (matches server-side MAX_IMAGE_SIZE)

    // ── Emoji Map ────────────────────────────────────────────
    const foodEmojis = {
        // Fruits
        apple: "🍎", banana: "🍌", orange: "🍊", lemon: "🍋",
        grape: "🍇", grapes: "🍇", watermelon: "🍉", strawberry: "🍓",
        pineapple: "🍍", mango: "🥭", kiwi: "🥝", avocado: "🥑",
        pear: "🍐", peach: "🍑", cherry: "🍒", coconut: "🥥",
        // Vegetables
        tomato: "🍅", carrot: "🥕", corn: "🌽", broccoli: "🥦",
        cucumber: "🥒", potato: "🥔", onion: "🧅", garlic: "🧄",
        pepper: "🌶️", "bell pepper": "🫑", mushroom: "🍄",
        lettuce: "🥬", spinach: "🥬", eggplant: "🍆",
        // Grains & Bread
        rice: "🍚", bread: "🍞", naan: "🫓", roti: "🫓", chapati: "🫓",
        pasta: "🍝", noodle: "🍜", spaghetti: "🍝", cereal: "🥣",
        // Meat & Protein
        chicken: "🍗", meat: "🥩", steak: "🥩", beef: "🥩",
        bacon: "🥓", egg: "🥚", "fried egg": "🍳",
        fish: "🐟", shrimp: "🦐", sushi: "🍣", seafood: "🦞",
        // Dairy
        cheese: "🧀", butter: "🧈", milk: "🥛", yogurt: "🥛",
        paneer: "🧀", cream: "🍦",
        // Dishes
        pizza: "🍕", burger: "🍔", sandwich: "🥪", taco: "🌮",
        burrito: "🌯", hotdog: "🌭", fries: "🍟", "french fries": "🍟",
        salad: "🥗", soup: "🍲", stew: "🍲", curry: "🍛",
        biryani: "🍛", dal: "🍲", samosa: "🥟", dumpling: "🥟",
        "fried rice": "🍛", wrap: "🌯", bowl: "🥗",
        // Desserts & Snacks
        cake: "🍰", cookie: "🍪", donut: "🍩", doughnut: "🍩",
        chocolate: "🍫", candy: "🍬", "ice cream": "🍨", pie: "🥧",
        popcorn: "🍿", pretzel: "🥨", waffle: "🧇", pancake: "🥞",
        // Beverages
        coffee: "☕", tea: "🍵", juice: "🧃", smoothie: "🥤",
        water: "💧", soda: "🥤", wine: "🍷", beer: "🍺",
        // Condiments
        honey: "🍯", sauce: "🫙", ketchup: "🫙", oil: "🫒",
        salt: "🧂",
    };

    function getFoodEmoji(name) {
        const key = name.toLowerCase();
        for (const [k, v] of Object.entries(foodEmojis)) {
            if (key.includes(k)) return v;
        }
        return "🍽️";
    }

    // ── Socket Setup ─────────────────────────────────────────
    function initSocket() {
        socket = io();

        socket.on("connect", () => {
            setStatus("Connected", true);
        });

        socket.on("disconnect", () => {
            setStatus("Disconnected", false);
        });

        socket.on("connect_error", () => {
            setStatus("Connection error", false);
        });

        socket.on("connection_status", (data) => {
            if (!data.gemini_available) {
                setStatus("API key needed", false);
            }
        });

        socket.on("detection_result", handleDetectionResult);
    }

    function setStatus(text, connected) {
        statusText.textContent = text;
        statusDot.className = "status-dot" + (connected ? " connected" : " error");
    }

    // ── Camera Setup ─────────────────────────────────────────
    async function initCamera() {
        const constraintsList = [
            {
                video: {
                    width: { ideal: 1920 },
                    height: { ideal: 1080 },
                    facingMode: "environment"
                },
                audio: false
            },
            {
                video: {
                    width: { ideal: 1280 },
                    height: { ideal: 720 },
                    facingMode: "environment"
                },
                audio: false
            },
            {
                video: true,
                audio: false
            }
        ];

        let stream = null;
        let error = null;

        for (const constraints of constraintsList) {
            try {
                stream = await navigator.mediaDevices.getUserMedia(constraints);
                if (stream) break;
            } catch (err) {
                error = err;
                console.warn("Camera constraint failed, trying next:", err);
            }
        }

        if (!stream) {
            console.error("All camera constraints failed:", error);
            cameraStatus.querySelector(".camera-status-icon").innerHTML = '<svg viewBox="0 0 48 48" width="48" height="48" fill="none"><circle cx="24" cy="24" r="20" stroke="var(--danger)" stroke-width="2"/><path d="M16 16l16 16M32 16L16 32" stroke="var(--danger)" stroke-width="2.5" stroke-linecap="round"/></svg>';
            cameraStatus.querySelector("p").textContent =
                "Camera access denied or unavailable. Please check permissions.";
            return;
        }

        try {
            video.srcObject = stream;
            
            // Force play to ensure streams start in all browsers
            video.play().catch(e => console.warn("Video play request failed:", e));

            const onMetadataLoaded = () => {
                if (cameraReady) return;
                const ratio = Math.min(MAX_SEND_SIZE / video.videoWidth, MAX_SEND_SIZE / video.videoHeight, 1);
                canvas.width = Math.round(video.videoWidth * ratio);
                canvas.height = Math.round(video.videoHeight * ratio);
                cameraReady = true;
                cameraStatus.classList.add("hidden-status");
                captureBtn.disabled = false;
                autoDetectBtn.disabled = false;
            };

            // Listen to multiple indicators that the camera stream has started
            video.addEventListener("loadedmetadata", onMetadataLoaded);
            video.addEventListener("loadeddata", onMetadataLoaded);
            video.addEventListener("canplay", onMetadataLoaded);

            // Safety fallback in case event listeners fail to trigger but video has valid dimensions
            setTimeout(() => {
                if (!cameraReady && video.videoWidth > 0) {
                    onMetadataLoaded();
                }
            }, 1000);

        } catch (err) {
            console.error("Stream assignment error:", err);
            cameraStatus.querySelector(".camera-status-icon").innerHTML = '<svg viewBox="0 0 48 48" width="48" height="48" fill="none"><circle cx="24" cy="24" r="20" stroke="var(--danger)" stroke-width="2"/><path d="M16 16l16 16M32 16L16 32" stroke="var(--danger)" stroke-width="2.5" stroke-linecap="round"/></svg>';
            cameraStatus.querySelector("p").textContent = "Error initializing camera stream.";
        }
    }

    // ── Capture & Preview ─────────────────────────────────────
    function captureFrame() {
        if (!cameraReady) return null;
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        return canvas.toDataURL("image/jpeg", 0.75);
    }

    function capturePreview() {
        if (!cameraReady) return;
        const frame = captureFrame();
        if (!frame) return;

        // Show the captured frame as an image preview (freeze the camera)
        uploadPreview.src = frame;
        uploadPreview.classList.remove("hidden");
        video.style.display = "none";

        stagedImage = frame;
        showConfirmControls(true);
    }

    function showConfirmControls(show) {
        if (show) {
            confirmControls.classList.remove("hidden");
            captureBtn.disabled = true;
            uploadBtn.disabled = true;
        } else {
            confirmControls.classList.add("hidden");
            captureBtn.disabled = false;
            uploadBtn.disabled = false;
        }
    }

    function retake() {
        stagedImage = null;
        uploadPreview.classList.add("hidden");
        uploadPreview.src = "";
        video.style.display = "";
        showConfirmControls(false);
    }

    function sendToBackend() {
        if (isDetecting || !stagedImage) return;

        // Client-side cooldown check
        const now = Date.now();
        const remaining = Math.ceil((cooldownUntil - now) / 1000);
        if (remaining > 0) return;

        isDetecting = true;
        lastSentImage = stagedImage;

        // UI: show scanning state
        showPanel("loading");
        scanOverlay.classList.remove("hidden");
        confirmBtn.disabled = true;
        confirmBtn.querySelector(".btn-label").textContent = "Scanning...";
        confirmBtn.classList.add("scanning");

        socket.emit("detect_frame", { image: stagedImage });
    }

    function startCooldown(seconds) {
        cooldownUntil = Date.now() + seconds * 1000;
        confirmBtn.disabled = true;

        if (cooldownTimer) clearInterval(cooldownTimer);
        cooldownTimer = setInterval(() => {
            const left = Math.ceil((cooldownUntil - Date.now()) / 1000);
            if (left <= 0) {
                clearInterval(cooldownTimer);
                cooldownTimer = null;
                confirmBtn.disabled = false;
                confirmBtn.querySelector(".btn-label").textContent = "Confirm & Scan";
            } else {
                confirmBtn.querySelector(".btn-label").textContent = `Wait ${left}s`;
            }
        }, 500);
    }

    function handleDetectionResult(data) {
        isDetecting = false;
        scanOverlay.classList.add("hidden");
        confirmBtn.classList.remove("scanning");
        confirmBtn.querySelector(".btn-label").textContent = "Confirm & Scan";
        confirmBtn.disabled = false;

        if (data.error) {
            if (data.rate_limited) {
                startCooldown(data.retry_after || COOLDOWN_SECS);
            } else {
                confirmBtn.disabled = false;
            }
            showPanel("error");
            errorMessage.textContent = data.message || "Detection failed";
            return;
        }

        if (!data.detected) {
            showPanel("nodetect");
            noDetectMessage.textContent =
                data.message || "No food detected. Try a clearer photo.";
            startCooldown(COOLDOWN_SECS);
            return;
        }

        // Render results
        renderResults(data.items);
        
        // Add offline banner with interactive correction if running in offline mode
        if (data.offline_mode) {
            const detectedName = data.items[0].name.toLowerCase();
            
            // Generate quick selection cards for popular items
            const popularKeys = ["apple", "banana", "orange", "tomato", "carrot", "strawberry", "mango", "cucumber", "broccoli", "avocado", "potato", "onion"];
            let gridHtml = `<div class="offline-grid">`;
            popularKeys.forEach(key => {
                const isSelected = key === detectedName ? "active" : "";
                const emoji = getFoodEmoji(key);
                gridHtml += `
                    <button class="offline-card ${isSelected}" data-food="${key}">
                        <span class="offline-card-emoji">${emoji}</span>
                        <span class="offline-card-name">${key}</span>
                    </button>
                `;
            });
            gridHtml += `</div>`;

            let selectOptions = "";
            if (localNutritionDB) {
                Object.keys(localNutritionDB).sort().forEach(key => {
                    const selectedAttr = key === detectedName ? "selected" : "";
                    selectOptions += `<option value="${key}" ${selectedAttr}>${key.toUpperCase()}</option>`;
                });
            }
            
            resultDisplay.innerHTML = `
                <div class="offline-banner">
                    <div class="offline-title-row">
                        <span>🔌 Offline Mode (API Quota Exceeded)</span>
                        <span class="badge-accent">Manual Selector Active</span>
                    </div>
                    <span class="offline-desc">Your Gemini API key is currently rate-limited on the free tier. Tap any item below to view full nutritional details instantly!</span>
                    
                    ${gridHtml}

                    <div class="correction-tool">
                        <label for="offlineCorrection">All items search:</label>
                        <select id="offlineCorrection">
                            ${selectOptions || `<option value="${detectedName}">${detectedName.toUpperCase()}</option>`}
                        </select>
                    </div>
                </div>
            ` + resultDisplay.innerHTML;

            // Attach event listener for manual correction override
            setTimeout(() => {
                const selectEl = $("#offlineCorrection");
                if (selectEl) {
                    selectEl.addEventListener("change", (e) => {
                        applyOfflineCorrection(e.target.value);
                    });
                }
                
                document.querySelectorAll(".offline-card").forEach(card => {
                    card.addEventListener("click", () => {
                        applyOfflineCorrection(card.getAttribute("data-food"));
                    });
                });
            }, 50);
        }

        showPanel("result");

        // Use a shorter cooldown for cached responses so repeated same-image lookups are safe.
        startCooldown(data.cached ? 2 : COOLDOWN_SECS);

        // Add to history
        data.items.forEach((item) => {
            addToHistory(item);
        });
    }

    function applyOfflineCorrection(foodKey) {
        if (!localNutritionDB || !localNutritionDB[foodKey]) return;
        
        const food = localNutritionDB[foodKey];
        const estimated_total = Math.round((food.weight / 100) * food.calories_per_100g);
        
        // 1. Re-render the detection card
        const correctedItems = [{
            name: foodKey.charAt(0).toUpperCase() + foodKey.slice(1),
            category: ["tomato", "carrot", "cucumber", "broccoli", "potato", "onion", "spinach", "bell pepper"].includes(foodKey) ? "vegetable" : "fruit",
            confidence: 1.0,
            calories_per_100g: food.calories_per_100g,
            estimated_weight_g: food.weight,
            estimated_total_calories: estimated_total,
            nutrients: {
                protein_g: food.protein,
                carbs_g: food.carbs,
                fat_g: food.fat,
                fiber_g: food.fiber,
                sugar_g: food.sugar,
                vitamin_c_mg: food.vitamin_c,
                potassium_mg: food.potassium
            },
            health_benefits: food.benefits,
            fun_fact: food.fact
        }];

        renderResults(correctedItems);
        
        // Generate quick selection cards
        const popularKeys = ["apple", "banana", "orange", "tomato", "carrot", "strawberry", "mango", "cucumber", "broccoli", "avocado", "potato", "onion"];
        let gridHtml = `<div class="offline-grid">`;
        popularKeys.forEach(key => {
            const isSelected = key === foodKey ? "active" : "";
            const emoji = getFoodEmoji(key);
            gridHtml += `
                <button class="offline-card ${isSelected}" data-food="${key}">
                    <span class="offline-card-emoji">${emoji}</span>
                    <span class="offline-card-name">${key}</span>
                </button>
            `;
        });
        gridHtml += `</div>`;

        // Re-inject the offline banner but keep the selected correction active
        let selectOptions = "";
        Object.keys(localNutritionDB).sort().forEach(key => {
            const selectedAttr = key === foodKey ? "selected" : "";
            selectOptions += `<option value="${key}" ${selectedAttr}>${key.toUpperCase()}</option>`;
        });

        resultDisplay.innerHTML = `
            <div class="offline-banner">
                <div class="offline-title-row">
                    <span>🔌 Offline Mode (API Quota Exceeded)</span>
                    <span class="badge-accent">Manual Selector Active</span>
                </div>
                <span class="offline-desc">Your Gemini API key is currently rate-limited on the free tier. Tap any item below to view full nutritional details instantly!</span>
                
                ${gridHtml}

                <div class="correction-tool">
                    <label for="offlineCorrection">All items search:</label>
                    <select id="offlineCorrection">
                        ${selectOptions}
                    </select>
                </div>
            </div>
        ` + resultDisplay.innerHTML;

        // Re-attach event listeners
        setTimeout(() => {
            const selectEl = $("#offlineCorrection");
            if (selectEl) {
                selectEl.addEventListener("change", (e) => {
                    applyOfflineCorrection(e.target.value);
                });
            }
            
            document.querySelectorAll(".offline-card").forEach(card => {
                card.addEventListener("click", () => {
                    applyOfflineCorrection(card.getAttribute("data-food"));
                });
            });
        }, 50);

        // 2. Correct the last scan history item!
        if (scanHistory.length > 0) {
            const lastIndex = scanHistory.length - 1;
            totalCalories -= scanHistory[lastIndex].calories; // subtract old calories
            
            scanHistory[lastIndex] = {
                name: correctedItems[0].name,
                calories: estimated_total,
                time: new Date(),
                emoji: getFoodEmoji(foodKey),
            };

            totalCalories += estimated_total; // add corrected calories
            renderHistory();
        }
    }

    function renderResults(items) {
        // Build individual item cards
        let html = items.map((item) => {
            const emoji = getFoodEmoji(item.name);
            const n = item.nutrients || {};
            const conf = Math.round((item.confidence || 0.9) * 100);

            return `
                <div class="result-header">
                    <div class="result-emoji">${emoji}</div>
                    <div class="result-info">
                        <div class="result-name">${item.name}</div>
                        <div class="result-category">${item.category || "food"}</div>
                        <div class="result-confidence">${conf}% confidence</div>
                    </div>
                    <div class="result-calories">
                        <div class="calorie-value">${Math.round(item.estimated_total_calories || 0)}</div>
                        <div class="calorie-label">calories</div>
                        <div class="calorie-sub">~${item.estimated_weight_g || "?"}g · ${item.calories_per_100g || "?"} kcal/100g</div>
                    </div>
                </div>

                <div class="nutrient-grid">
                    ${nutrientCard("Protein", n.protein_g, "g")}
                    ${nutrientCard("Carbs", n.carbs_g, "g")}
                    ${nutrientCard("Fat", n.fat_g, "g")}
                    ${nutrientCard("Fiber", n.fiber_g, "g")}
                    ${nutrientCard("Sugar", n.sugar_g, "g")}
                    ${nutrientCard("Vit C", n.vitamin_c_mg, "mg")}
                    ${nutrientCard("Potassium", n.potassium_mg, "mg")}
                    ${nutrientCard("Weight", item.estimated_weight_g, "g")}
                </div>

                ${item.health_benefits && item.health_benefits.length
                    ? `<div class="benefits-section">
                        <div class="benefits-title">✨ Health Benefits</div>
                        <div class="benefits-list">
                            ${item.health_benefits.map((b) => `<span class="benefit-tag">${b}</span>`).join("")}
                        </div>
                    </div>`
                    : ""
                }

                ${item.fun_fact
                    ? `<div class="fun-fact"><strong>💡 Fun Fact:</strong> ${item.fun_fact}</div>`
                    : ""
                }
            `;
        }).join('<div class="result-divider"></div>');

        // If multiple items detected, show a meal total summary at the top
        if (items.length > 1) {
            const totalCal = items.reduce((sum, i) => sum + Math.round(i.estimated_total_calories || 0), 0);
            const totalProtein = items.reduce((sum, i) => sum + (i.nutrients?.protein_g || 0), 0);
            const totalCarbs = items.reduce((sum, i) => sum + (i.nutrients?.carbs_g || 0), 0);
            const totalFat = items.reduce((sum, i) => sum + (i.nutrients?.fat_g || 0), 0);
            const totalWeight = items.reduce((sum, i) => sum + (i.estimated_weight_g || 0), 0);

            const mealSummary = `
                <div class="meal-summary">
                    <div class="meal-summary-header">
                        <span class="meal-summary-icon">🍽️</span>
                        <span class="meal-summary-title">Meal Total — ${items.length} items detected</span>
                    </div>
                    <div class="meal-summary-grid">
                        <div class="meal-stat meal-stat-cal">
                            <div class="meal-stat-value">${totalCal}</div>
                            <div class="meal-stat-label">Total Calories</div>
                        </div>
                        <div class="meal-stat">
                            <div class="meal-stat-value">${totalProtein.toFixed(1)}g</div>
                            <div class="meal-stat-label">Protein</div>
                        </div>
                        <div class="meal-stat">
                            <div class="meal-stat-value">${totalCarbs.toFixed(1)}g</div>
                            <div class="meal-stat-label">Carbs</div>
                        </div>
                        <div class="meal-stat">
                            <div class="meal-stat-value">${totalFat.toFixed(1)}g</div>
                            <div class="meal-stat-label">Fat</div>
                        </div>
                    </div>
                    <div class="meal-summary-sub">~${totalWeight}g total estimated weight</div>
                </div>
            `;
            html = mealSummary + html;
        }

        resultDisplay.innerHTML = html;
    }

    function nutrientCard(label, value, unit) {
        const v = value != null ? parseFloat(value).toFixed(1) : "—";
        return `
            <div class="nutrient-card">
                <div class="nutrient-value">${v}<span class="nutrient-unit">${value != null ? unit : ""}</span></div>
                <div class="nutrient-label">${label}</div>
            </div>
        `;
    }

    // ── Panel Visibility ─────────────────────────────────────
    function showPanel(name) {
        emptyState.classList.add("hidden");
        loadingState.classList.add("hidden");
        resultDisplay.classList.add("hidden");
        errorState.classList.add("hidden");
        noDetectState.classList.add("hidden");

        const map = {
            empty: emptyState,
            loading: loadingState,
            result: resultDisplay,
            error: errorState,
            nodetect: noDetectState,
        };
        if (map[name]) map[name].classList.remove("hidden");
    }

    // ── History ──────────────────────────────────────────────
    function addToHistory(item) {
        const cal = Math.round(item.estimated_total_calories || 0);
        totalCalories += cal;
        scanHistory.push({
            name: item.name,
            calories: cal,
            time: new Date(),
            emoji: getFoodEmoji(item.name),
        });

        renderHistory();
    }

    function renderHistory() {
        if (scanHistory.length === 0) {
            historyList.innerHTML = '<p class="history-empty">No scans yet</p>';
            totalCaloriesEl.textContent = "0 kcal";
            return;
        }

        historyList.innerHTML = scanHistory
            .slice()
            .reverse()
            .map((h) => {
                const time = h.time.toLocaleTimeString([], {
                    hour: "2-digit",
                    minute: "2-digit",
                });
                return `
                <div class="history-item">
                    <div class="history-item-emoji">${h.emoji}</div>
                    <div class="history-item-info">
                        <div class="history-item-name">${h.name}</div>
                        <div class="history-item-time">${time}</div>
                    </div>
                    <div class="history-item-cal">${h.calories}</div>
                </div>
            `;
            })
            .join("");

        totalCaloriesEl.textContent = totalCalories + " kcal";

        // Open history panel when items exist
        historyPanel.classList.add("open");
    }

    function clearHistory() {
        scanHistory = [];
        totalCalories = 0;
        renderHistory();
        historyPanel.classList.remove("open");
    }

    // ── Auto Scan ────────────────────────────────────────────
    function toggleAutoScan() {
        if (autoScanInterval) {
            clearInterval(autoScanInterval);
            autoScanInterval = null;
            autoDetectBtn.classList.remove("active");
            autoDetectBtn.querySelector(".btn-label").textContent = "Auto Scan";
        } else {
            autoDetectBtn.classList.add("active");
            autoDetectBtn.querySelector(".btn-label").textContent = "Stop Auto";
            startDetection(); // run once immediately
            autoScanInterval = setInterval(() => {
                if (!isDetecting) startDetection();
            }, 45000);  // 45s interval to stay well within free-tier quota
        }
    }

    // ── Image Upload ─────────────────────────────────────────
    function handleUpload() {
        fileInput.click();
    }

    function processUploadedFile(file) {
        if (!file || !file.type.startsWith("image/")) return;

        const reader = new FileReader();
        reader.onload = (e) => {
            const img = new Image();
            img.onload = () => {
                // Resize on canvas to match MAX_SEND_SIZE (same as webcam)
                const ratio = Math.min(MAX_SEND_SIZE / img.width, MAX_SEND_SIZE / img.height, 1);
                const w = Math.round(img.width * ratio);
                const h = Math.round(img.height * ratio);

                const offscreen = document.createElement("canvas");
                offscreen.width = w;
                offscreen.height = h;
                const octx = offscreen.getContext("2d");
                octx.drawImage(img, 0, 0, w, h);
                const resizedDataUrl = offscreen.toDataURL("image/jpeg", 0.75);

                // Show preview only — don't send yet
                uploadPreview.src = e.target.result;
                uploadPreview.classList.remove("hidden");
                video.style.display = "none";
                cameraStatus.classList.add("hidden-status");

                stagedImage = resizedDataUrl;
                showConfirmControls(true);
            };
            img.src = e.target.result;
        };
        reader.readAsDataURL(file);
    }

    // ── Event Listeners ──────────────────────────────────────
    captureBtn.addEventListener("click", capturePreview);
    confirmBtn.addEventListener("click", sendToBackend);
    retakeBtn.addEventListener("click", retake);
    autoDetectBtn.addEventListener("click", toggleAutoScan);
    retryBtn.addEventListener("click", () => {
        sendToBackend();
    });
    clearHistoryBtn.addEventListener("click", clearHistory);
    uploadBtn.addEventListener("click", handleUpload);
    fileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            processUploadedFile(e.target.files[0]);
            fileInput.value = "";
        }
    });

    // Keyboard shortcut: Space to capture
    document.addEventListener("keydown", (e) => {
        if (e.code === "Space" && e.target === document.body) {
            e.preventDefault();
            if (stagedImage) {
                sendToBackend();
            } else {
                capturePreview();
            }
        }
    });

    // ── Init ─────────────────────────────────────────────────
    async function loadNutritionDB() {
        try {
            const res = await fetch("/api/nutrition");
            if (res.ok) {
                localNutritionDB = await res.json();
                console.log("🥗 Local fallback database loaded successfully!");
            }
        } catch (e) {
            console.warn("Could not load local nutrition DB:", e);
        }
    }

    initSocket();
    initCamera();
    loadNutritionDB();
})();
