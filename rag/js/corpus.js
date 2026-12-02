// corpus.js — a small, self-contained knowledge base for the live demo.
// Canonical RAG use case: product support / policy Q&A for a fictional company.
// Users can also paste their own docs in the UI.

export const CORPUS = [
  {
    id: "warranty",
    title: "Warranty Policy",
    text:
      "The Northwind One home robot includes a limited warranty valid for 24 months from the date of purchase. " +
      "The warranty covers manufacturing defects in materials and workmanship. " +
      "It does not cover accidental damage, water damage, or damage caused by unauthorized repairs. " +
      "To make a warranty claim, contact support with your order number and a description of the issue. " +
      "Replacement units are shipped within five business days once a claim is approved.",
  },
  {
    id: "returns",
    title: "Returns and Refunds",
    text:
      "You may return the Northwind One for a full refund within 30 days of delivery. " +
      "The device must be returned in its original packaging with all accessories included. " +
      "Refunds are processed to the original payment method within seven business days of receiving the returned unit. " +
      "Return shipping is free for orders placed within the United States. " +
      "Opened software subscriptions are non-refundable.",
  },
  {
    id: "battery",
    title: "Battery and Charging",
    text:
      "The Northwind One battery lasts up to eight hours of continuous operation on a single charge. " +
      "A full charge takes approximately three hours using the included charging dock. " +
      "The robot automatically returns to its dock when the battery drops below fifteen percent. " +
      "To preserve battery health, avoid storing the device fully discharged for long periods. " +
      "The battery is rated for roughly one thousand charge cycles before capacity noticeably declines.",
  },
  {
    id: "setup",
    title: "Getting Started and Setup",
    text:
      "To set up your Northwind One, remove it from the box, place it on the charging dock, and power it on with the top button. " +
      "Download the Northwind companion app and follow the on-screen pairing instructions. " +
      "Initial mapping of your home takes about fifteen minutes on the first run. " +
      "Keep the area well lit during the first mapping run for best results. " +
      "You can rename rooms and set no-go zones from the app after mapping completes.",
  },
  {
    id: "wifi",
    title: "Wi-Fi and Connectivity",
    text:
      "The Northwind One connects to 2.4 GHz and 5 GHz Wi-Fi networks. " +
      "If the robot fails to connect, move it closer to the router during setup and confirm the password is correct. " +
      "The device does not support captive-portal or enterprise networks that require a browser login. " +
      "A stable connection is required for remote control and software updates. " +
      "You can switch networks at any time from the app's connectivity settings.",
  },
  {
    id: "safety",
    title: "Safety Guidelines",
    text:
      "Do not operate the Northwind One near open flames, wet floors, or on staircases without the edge-detection sensor enabled. " +
      "Keep small children and pets away from the moving brush during operation. " +
      "The robot is designed for indoor use only and should not be exposed to rain. " +
      "If the device emits smoke or an unusual smell, power it off immediately and contact support. " +
      "Always unplug the charging dock before cleaning it.",
  },
  {
    id: "subscription",
    title: "Northwind Plus Subscription",
    text:
      "Northwind Plus is an optional subscription that adds advanced room-specific cleaning schedules and priority support. " +
      "It costs nine dollars per month or ninety dollars per year. " +
      "New device owners receive a 30-day free trial of Northwind Plus. " +
      "You can cancel the subscription at any time from the app, and access continues until the end of the billing period. " +
      "The core cleaning features work without a subscription.",
  },
  {
    id: "privacy",
    title: "Privacy and Data",
    text:
      "The Northwind One stores home maps locally on the device by default. " +
      "Map and usage data are only uploaded to the cloud if you enable cloud backup in the app. " +
      "Camera-based obstacle photos are processed on-device and are not shared with third parties. " +
      "You can delete all stored maps and history from the app's privacy menu at any time. " +
      "Northwind does not sell personal data to advertisers.",
  },
];

// Example questions with gold answers — used to demonstrate the accuracy metric.
export const SAMPLE_QUESTIONS = [
  {
    q: "How long is the warranty and what does it cover?",
    gold: "The warranty lasts 24 months and covers manufacturing defects in materials and workmanship, but not accidental or water damage.",
  },
  { q: "Can I get a refund, and how long do I have?", gold: "Yes, you can return it for a full refund within 30 days of delivery in original packaging." },
  { q: "How long does the battery last on one charge?", gold: "Up to eight hours of continuous operation, with a three-hour full charge." },
  { q: "Does it work on 5 GHz Wi-Fi?", gold: "Yes, it connects to both 2.4 GHz and 5 GHz Wi-Fi networks, but not enterprise or captive-portal networks." },
  { q: "How much does Northwind Plus cost?", gold: "Nine dollars per month or ninety dollars per year, with a 30-day free trial." },
  { q: "Is my home map data uploaded to the cloud?", gold: "No, maps are stored locally by default and only uploaded if you enable cloud backup." },
];
