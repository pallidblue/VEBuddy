const uint8_t LED_PIN = 3; 
unsigned long halfPeriod;  // µs
unsigned long nextToggle;
bool ledState = false;
bool running = false;

void startFlicker(int f) {
  halfPeriod = 500000UL / f;
  ledState = true;
  digitalWrite(LED_PIN, HIGH);
  nextToggle = micros() + halfPeriod;
  running = true;
  Serial.println("STARTED");
}

void stopFlicker() {
  running = false;
  digitalWrite(LED_PIN, LOW);
  Serial.println("STOPPED");
}

void readSerial() {
  static char buf[16];
  static uint8_t n = 0;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') {
      buf[n] = 0; n = 0;
      int f;
      if (sscanf(buf, "S %d", &f) == 1 && f > 0) startFlicker(f);
      else if (buf[0] == 'X') stopFlicker();
    } else if (n < sizeof(buf) - 1) buf[n++] = c;
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_PIN, OUTPUT);
}

void loop() {
  if (running && (long)(micros() - nextToggle) >= 0) {
    ledState = !ledState;
    digitalWrite(LED_PIN, ledState);
    nextToggle += halfPeriod;
  }
  readSerial();
}