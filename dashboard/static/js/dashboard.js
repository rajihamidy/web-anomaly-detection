/* =========================================================
   REAL-TIME CYBERSECURITY SOC DASHBOARD
   MASTER'S PROJECT
========================================================= */

"use strict";


/* =========================================================
   GLOBALS
========================================================= */

let trafficChart = null;
let dashboardRequest = null;


/* =========================================================
   DOM HELPER
========================================================= */

function el(id) {

    return document.getElementById(id);

}


function setText(id, value) {

    const element = el(id);

    if (element) {
        element.textContent = value;
    }

}


/* =========================================================
   NUMBER FORMAT
========================================================= */

function number(value) {

    return Number(value || 0)
        .toLocaleString("en-NG");

}


/* =========================================================
   CLOCK
========================================================= */

function updateClock() {

    setText(
        "clock",
        new Date().toLocaleTimeString(
            "en-NG",
            {
                hour12: false
            }
        )
    );

}


updateClock();

setInterval(
    updateClock,
    1000
);


/* =========================================================
   HTML ESCAPE
========================================================= */

function escapeHtml(value) {

    const div =
        document.createElement("div");

    div.textContent =
        value ?? "";

    return div.innerHTML;

}


/* =========================================================
   UPDATE KPI CARDS
========================================================= */

function updateKPI(summary) {

    summary = summary || {};


    const total =
        Number(
            summary.total_detections || 0
        );


    const normal =
        Number(
            summary.normal_detections || 0
        );


    const attacks =
        Number(
            summary.attack_detections || 0
        );


    const rate =
        Number(
            summary.attack_rate_percent || 0
        );


    const activeAlerts =
        Number(
            summary.active_alerts || 0
        );


    const totalAlerts =
        Number(
            summary.total_alerts || 0
        );


    setText(
        "totalDetections",
        number(total)
    );


    setText(
        "normalDetections",
        number(normal)
    );


    setText(
        "attackDetections",
        number(attacks)
    );


    setText(
        "attackRate",
        rate.toFixed(2) + "%"
    );


    setText(
        "activeAlerts",
        number(activeAlerts)
    );


    /* =====================================================
       SECURITY OVERVIEW
    ===================================================== */

    setText(
        "securityRate",
        rate.toFixed(2) + "%"
    );


    setText(
        "overviewNormal",
        number(normal)
    );


    setText(
        "overviewAttacks",
        number(attacks)
    );


    setText(
        "totalAlerts",
        number(totalAlerts)
    );


    /* =====================================================
       SECURITY RING
    ===================================================== */

    updateSecurityRing(rate);

}


/* =========================================================
   SECURITY RING
========================================================= */

function updateSecurityRing(rate) {

    const ring =
        document.querySelector(
            ".security-ring"
        );


    if (!ring) {
        return;
    }


    const percentage =
        Math.min(
            Math.max(
                Number(rate) || 0,
                0
            ),
            100
        );


    const degrees =
        percentage * 3.6;


    ring.style.background =
        `conic-gradient(
            #ef4444 0deg ${degrees}deg,
            #172033 ${degrees}deg 360deg
        )`;

}


/* =========================================================
   TRAFFIC CHART
========================================================= */

function updateTrafficChart(summary) {

    summary = summary || {};


    const normal =
        Number(
            summary.normal_detections || 0
        );


    const attacks =
        Number(
            summary.attack_detections || 0
        );


    const canvas =
        el("trafficChart");


    if (!canvas) {
        return;
    }


    if (trafficChart) {

        trafficChart.destroy();

        trafficChart = null;

    }


    trafficChart =
        new Chart(
            canvas,
            {

                type: "bar",

                data: {

                    labels: [
                        "Normal Traffic",
                        "Attack Traffic"
                    ],

                    datasets: [

                        {

                            label:
                                "Traffic Classification",

                            data: [
                                normal,
                                attacks
                            ],

                            borderRadius: 7,

                            borderSkipped: false,

                            backgroundColor: [
                                "rgba(34,197,94,.65)",
                                "rgba(239,68,68,.75)"
                            ],

                            borderColor: [
                                "#22c55e",
                                "#ef4444"
                            ],

                            borderWidth: 1

                        }

                    ]

                },


                options: {

                    responsive: true,

                    maintainAspectRatio: false,

                    animation: {
                        duration: 500
                    },

                    plugins: {

                        legend: {
                            display: false
                        },

                        tooltip: {

                            callbacks: {

                                label:
                                    function(context) {

                                        return (
                                            " " +
                                            Number(
                                                context.raw || 0
                                            ).toLocaleString(
                                                "en-NG"
                                            ) +
                                            " detections"
                                        );

                                    }

                            }

                        }

                    },


                    scales: {

                        x: {

                            grid: {
                                display: false
                            },

                            ticks: {
                                color: "#64748b"
                            }

                        },


                        y: {

                            beginAtZero: true,

                            grid: {
                                color:
                                    "rgba(148,163,184,.07)"
                            },

                            ticks: {

                                color: "#64748b",

                                callback:
                                    function(value) {

                                        return Number(
                                            value
                                        ).toLocaleString(
                                            "en-NG"
                                        );

                                    }

                            }

                        }

                    }

                }

            }
        );

}


/* =========================================================
   PIPELINE STATUS NORMALIZATION
========================================================= */

function normalizeStatus(status) {

    if (
        status === null ||
        status === undefined
    ) {

        return "UNKNOWN";

    }


    return String(status)
        .trim()
        .toUpperCase();

}


/* =========================================================
   UPDATE PIPELINE HEALTH CARD
========================================================= */

function updateHealth(
    statusId,
    indicatorId,
    status
) {

    const normalized =
        normalizeStatus(status);


    setText(
        statusId,
        normalized
    );


    const indicator =
        el(indicatorId);


    const statusElement =
        el(statusId);


    if (indicator) {

        indicator.className = "";

    }


    if (statusElement) {

        statusElement.classList.remove(
            "status-running",
            "status-error",
            "status-offline"
        );

    }


    /* =====================================================
       ONLINE / RUNNING STATES
    ===================================================== */

    if (
        normalized === "RUNNING" ||
        normalized === "CONNECTED" ||
        normalized === "ONLINE" ||
        normalized === "ACTIVE"
    ) {

        if (indicator) {

            indicator.classList.add(
                "running"
            );

        }

        if (statusElement) {

            statusElement.classList.add(
                "status-running"
            );

        }

        return;

    }


    /* =====================================================
       ERROR STATES
    ===================================================== */

    if (
        normalized === "ERROR" ||
        normalized === "FAILED" ||
        normalized === "FAILURE"
    ) {

        if (indicator) {

            indicator.classList.add(
                "error"
            );

        }

        if (statusElement) {

            statusElement.classList.add(
                "status-error"
            );

        }

        return;

    }


    /* =====================================================
       OFFLINE / STOPPED
    ===================================================== */

    if (indicator) {

        indicator.classList.add(
            "stopped"
        );

    }

    if (statusElement) {

        statusElement.classList.add(
            "status-offline"
        );

    }

}


/* =========================================================
   UPDATE PIPELINE FROM /api/dashboard
========================================================= */

function updatePipeline(pipeline) {

    pipeline =
        pipeline || {};


    /* =====================================================
       CAPTURE
    ===================================================== */

    updateHealth(
        "captureStatus",
        "captureIndicator",
        pipeline.capture ||
        "UNKNOWN"
    );


    /* =====================================================
       FLOW EXTRACTION
    ===================================================== */

    updateHealth(
        "flowStatus",
        "flowIndicator",
        pipeline.flow_extraction ||
        "UNKNOWN"
    );


    /* =====================================================
       ML DETECTION
    ===================================================== */

    updateHealth(
        "mlStatus",
        "mlIndicator",
        pipeline.ml_detection ||
        "UNKNOWN"
    );


    /* =====================================================
       DATABASE
    ===================================================== */

    updateHealth(
        "databaseStatus",
        "databaseIndicator",
        pipeline.database ||
        "UNKNOWN"
    );


    /* =====================================================
       SYSTEM
    ===================================================== */

    const systemStatus =
        pipeline.system ||
        "UNKNOWN";


    setText(
        "systemDatabase",
        pipeline.database ||
        "UNKNOWN"
    );


    /* =====================================================
       LAST DETECTION
    ===================================================== */

    if (
        pipeline.last_detection
    ) {

        setText(
            "lastDetection",
            formatTime(
                pipeline.last_detection
            )
        );

    }


    /* =====================================================
       LAST UPDATE
    ===================================================== */

    if (
        pipeline.last_activity
    ) {

        setText(
            "lastUpdate",
            formatTime(
                pipeline.last_activity
            )
        );

    }


    /* =====================================================
       UPDATE LIVE PILL
    ===================================================== */

    updateLiveIndicator(
        systemStatus
    );

}


/* =========================================================
   LIVE SYSTEM INDICATOR
========================================================= */

function updateLiveIndicator(status) {

    const pill =
        document.querySelector(
            ".live-pill"
        );


    const pulse =
        document.querySelector(
            ".live-pulse"
        );


    if (!pill) {
        return;
    }


    const normalized =
        normalizeStatus(status);


    if (
        normalized === "ONLINE" ||
        normalized === "RUNNING" ||
        normalized === "ACTIVE"
    ) {

        pill.style.color =
            "#4ade80";

        pill.style.borderColor =
            "rgba(34,197,94,.18)";

        pill.style.background =
            "rgba(34,197,94,.07)";


        if (pulse) {

            pulse.style.background =
                "#22c55e";

        }

    }

    else {

        pill.style.color =
            "#f59e0b";

        pill.style.borderColor =
            "rgba(245,158,11,.18)";

        pill.style.background =
            "rgba(245,158,11,.07)";


        if (pulse) {

            pulse.style.background =
                "#f59e0b";

        }

    }

}


/* =========================================================
   RECENT DETECTIONS
========================================================= */

function updateDetections(
    detections
) {

    detections =
        Array.isArray(detections)
            ? detections
            : [];


    const table =
        el("detectionsTable");


    if (!table) {
        return;
    }


    setText(
        "detectionCount",
        detections.length +
        " EVENTS"
    );


    if (
        detections.length === 0
    ) {

        table.innerHTML = `

            <tr>

                <td
                    colspan="6"
                    class="loading">

                    No detection records available.

                </td>

            </tr>

        `;


        setText(
            "lastDetection",
            "No detection"
        );


        return;

    }


    table.innerHTML =
        detections
            .map(
                item => {

                    const prediction =
                        item.prediction ??
                        "-";


                    const detection =
                        item.detection ||
                        "-";


                    const source =
                        item.source ||
                        "-";


                    const destination =
                        item.destination ||
                        "-";


                    const timestamp =
                        item.timestamp ||
                        "-";


                    const probability =
                        formatProbability(
                            item.probability
                        );


                    const attack =
                        String(
                            detection
                        ).toUpperCase()
                        === "ATTACK"
                        ||
                        String(
                            prediction
                        ) === "1";


                    return `

                        <tr>

                            <td>
                                ${escapeHtml(
                                    formatTime(
                                        timestamp
                                    )
                                )}
                            </td>


                            <td>
                                ${escapeHtml(
                                    source
                                )}
                            </td>


                            <td>
                                ${escapeHtml(
                                    destination
                                )}
                            </td>


                            <td>

                                <span class="
                                    badge
                                    ${
                                        attack
                                            ? "attack"
                                            : "normal"
                                    }
                                ">

                                    ${
                                        attack
                                            ? "1"
                                            : "0"
                                    }

                                </span>

                            </td>


                            <td>

                                <span class="
                                    badge
                                    ${
                                        attack
                                            ? "attack"
                                            : "normal"
                                    }
                                ">

                                    ${escapeHtml(
                                        String(
                                            detection
                                        ).toUpperCase()
                                    )}

                                </span>

                            </td>


                            <td class="probability">

                                ${probability}

                            </td>

                        </tr>

                    `;

                }
            )
            .join("");


    setText(
        "lastDetection",
        formatTime(
            detections[0].timestamp
        )
    );

}



/* =========================================================
   SECURITY ALERTS
========================================================= */

function updateAlerts(alerts) {

    alerts = Array.isArray(alerts) ? alerts : [];

    const table = el("alertsTable");
    if (!table) {
        return;
    }

    setText("alertCount", alerts.length + " ALERTS");

    if (alerts.length === 0) {
        table.innerHTML = `
            <tr>
                <td colspan="5" class="loading">
                    No active security alerts.
                </td>
            </tr>
        `;
        return;
    }

    table.innerHTML = alerts.map(item => {

        const source =
            item.source || item.src_ip || "-";

        const destination =
            item.destination || item.dst_ip || "-";

        const timestamp =
            item.timestamp || item.created_at || "-";

        const probability =
            formatProbability(
                item.probability ?? item.confidence
            );

        return `
            <tr>
                <td>${escapeHtml(formatTime(timestamp))}</td>
                <td>${escapeHtml(source)}</td>
                <td>${escapeHtml(destination)}</td>
                <td class="probability">${escapeHtml(probability)}</td>
                <td><span class="badge attack">ATTACK</span></td>
            </tr>
        `;

    }).join("");
}


/* =========================================================
   PROBABILITY FORMATTER
========================================================= */

function formatProbability(
    value
) {

    if (
        value === null ||
        value === undefined ||
        value === ""
    ) {

        return "-";

    }


    let numberValue =
        Number(value);


    if (
        Number.isNaN(
            numberValue
        )
    ) {

        return "-";

    }


    /*
       Backend returns probability as
       decimal between 0 and 1.

       Example:
       0.035 -> 3.50%
    */

    if (
        numberValue <= 1
    ) {

        numberValue *= 100;

    }


    return numberValue.toFixed(2) + "%";

}


/* =========================================================
   TIME FORMATTER
========================================================= */

function formatTime(
    value
) {

    if (!value) {

        return "-";

    }


    /*
       Backend timestamp format:

       2026-08-21 16:57:35

       JavaScript may not parse this
       consistently in every browser.

       Convert it to:

       2026-08-21T16:57:35
    */

    let normalized =
        String(value);


    if (
        /^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$/
            .test(normalized)
    ) {

        normalized =
            normalized.replace(
                " ",
                "T"
            );

    }


    const date =
        new Date(normalized);


    if (
        !Number.isNaN(
            date.getTime()
        )
    ) {

        return date.toLocaleTimeString(
            "en-NG",
            {
                hour12: false
            }
        );

    }


    /*
       If parsing fails, show
       backend value instead.
    */

    return String(value);

}


/* =========================================================
   LOAD DASHBOARD
========================================================= */

async function loadDashboard() {

    /*
       Prevent overlapping requests
       when the 5-second timer and
       manual refresh happen together.
    */

    if (dashboardRequest) {

        return;

    }


    try {

        dashboardRequest =
            fetch(
                "/api/dashboard",
                {
                    method: "GET",
                    cache: "no-store",
                    headers: {
                        "Accept":
                            "application/json"
                    }
                }
            );


        const response =
            await dashboardRequest;


        if (!response.ok) {

            throw new Error(
                `Dashboard API returned ${response.status}`
            );

        }


        const data =
            await response.json();


        if (data.error) {

            throw new Error(
                data.message ||
                "Dashboard API error"
            );

        }


        /* =================================================
           UPDATE SUMMARY
        ================================================= */

        updateKPI(
            data.summary
        );


        /* =================================================
           UPDATE CHART
        ================================================= */

        updateTrafficChart(
            data.summary
        );


        /* =================================================
           UPDATE PIPELINE
        ================================================= */

        updatePipeline(
            data.pipeline
        );


        /* =================================================
           UPDATE LAST DETECTION
        ================================================= */

        if (
            data.last_detection
        ) {

            setText(
                "lastDetection",
                formatTime(
                    data.last_detection.timestamp
                )
            );

        }


        /* =================================================
           UPDATE DETECTIONS TABLE
        ================================================= */

        updateDetections(
            data.recent_detections ||
            []
        );


        updateAlerts(
            data.alerts ||
            []
        );


        /* =================================================
           DATABASE SYSTEM STATUS
        ================================================= */

        if (
            data.pipeline &&
            data.pipeline.database
        ) {

            setText(
                "systemDatabase",
                data.pipeline.database
            );

        }


        /* =================================================
           LAST UPDATE
        ================================================= */

        setText(
            "lastUpdate",
            new Date()
                .toLocaleTimeString(
                    "en-NG",
                    {
                        hour12: false
                    }
                )
        );


        console.log(
            "Dashboard updated:",
            data
        );

    }


    catch (error) {

        console.error(
            "Dashboard error:",
            error
        );


        /*
           Do not destroy existing
           dashboard values if the API
           temporarily fails.
        */

        setText(
            "lastUpdate",
            "API ERROR"
        );

    }


    finally {

        dashboardRequest =
            null;

    }

}


/* =========================================================
   REFRESH BUTTON
========================================================= */

const refreshButton =
    el("refreshButton");


if (refreshButton) {

    refreshButton.addEventListener(
        "click",
        async function() {

            if (
                dashboardRequest
            ) {

                return;

            }


            refreshButton.disabled =
                true;


            refreshButton.innerHTML =
                "<span>↻</span> Updating...";


            await loadDashboard();


            setTimeout(
                () => {

                    refreshButton.disabled =
                        false;

                    refreshButton.innerHTML =
                        "<span>↻</span> Refresh";

                },
                500
            );

        }
    );

}


/* =========================================================
   SIDEBAR NAVIGATION
========================================================= */

const navLinks =
    document.querySelectorAll(
        ".nav-link"
    );


navLinks.forEach(
    link => {

        link.addEventListener(
            "click",
            function() {

                navLinks.forEach(
                    item => {

                        item.classList.remove(
                            "active"
                        );

                    }
                );


                this.classList.add(
                    "active"
                );

            }
        );

    }
);


/* =========================================================
   ACTIVE SECTION DETECTION
========================================================= */

const sections =
    document.querySelectorAll(
        "main section[id]"
    );


if (
    "IntersectionObserver"
    in window
) {

    const sectionObserver =
        new IntersectionObserver(
            entries => {

                entries.forEach(
                    entry => {

                        if (
                            !entry.isIntersecting
                        ) {

                            return;

                        }


                        const id =
                            entry.target.id;


                        navLinks.forEach(
                            link => {

                                const target =
                                    link.getAttribute(
                                        "href"
                                    );


                                link.classList.toggle(
                                    "active",
                                    target ===
                                    "#" + id
                                );

                            }
                        );

                    }
                );

            },
            {
                root: null,

                rootMargin:
                    "-20% 0px -65% 0px",

                threshold: 0
            }
        );


    sections.forEach(
        section => {

            sectionObserver.observe(
                section
            );

        }
    );

}


/* =========================================================
   INITIAL LOAD
========================================================= */

document.addEventListener(
    "DOMContentLoaded",
    function() {

        loadDashboard();

    }
);


/* =========================================================
   REAL-TIME REFRESH
========================================================= */

setInterval(
    loadDashboard,
    5000
);