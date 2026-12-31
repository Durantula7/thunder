<template>
  <svg class="grid-sky" viewBox="0 0 1920 104" aria-hidden="true" preserveAspectRatio="none">
    <defs>
      <linearGradient id="lattice" x1="0" x2="1">
        <stop stop-color="#fff" stop-opacity="0" />
        <stop offset=".18" stop-color="#d0fff2" stop-opacity=".6" />
        <stop offset=".62" stop-color="#d0fff2" />
        <stop offset="1" stop-color="#d0fff2" stop-opacity="0" />
      </linearGradient>
      <g id="mast" stroke="currentColor" stroke-linecap="round" fill="none" stroke-linejoin="round">
        <path
          d="M-19 107L-8 64L-5 24L-1 3H1L5 24L8 64L19 107M-13 107L-5 69L4 57L-4 44L4 31L-3 19L2 10L0 3M13 107L5 69L-4 57L4 44L-4 31L3 19L-2 10L0 3M-18 105L12 87L-8 66H8L-12 87L18 105M-11 84H11M-15 97H15"
          stroke-width="1.55"
        />
        <path
          d="M-5 24H-27L-4 17H4L27 24H5M-6 44H-33L-5 35H5L33 44H6M-8 63H-36L-7 54H7L36 63H8"
          stroke-width="1.6"
        />
        <path
          d="M-22 24L-14 20L-9 24L-4 18M22 24L14 20L9 24L4 18M-28 44L-18 39L-12 44L-5 36M28 44L18 39L12 44L5 36M-31 63L-21 59L-13 63L-6 54M31 63L21 59L13 63L6 54"
        />
        <path d="M-26 24v6M26 24v6M-32 44v7M32 44v7M-35 63v7M35 63v7" stroke-width="2.5" />
      </g>
    </defs>
    <g fill="none" stroke="url(#lattice)" stroke-width=".9" opacity=".19">
      <path
        v-for="i in 19"
        :key="i"
        :d="
          'M 160 ' +
          (100 + i * 3) +
          ' C 450 ' +
          (40 + i * 3) +
          ', 514 ' +
          (3 + i * 5) +
          ', 735 ' +
          (26 + i * 5) +
          ' S 1230 ' +
          (166 - i * 3) +
          ', 1520 ' +
          (68 - i * 4) +
          ' S 1920 60, 2110 0'
        "
      />
    </g>
    <g color="#b4f7dc" opacity=".28">
      <use href="#mast" transform="translate(513 12) scale(.94)" />
      <use href="#mast" transform="translate(651 46) scale(.62)" />
      <g stroke="currentColor" stroke-width=".95" fill="none">
        <path
          d="M383 70Q420 80 488 39Q588 86 635 65Q687 94 733 70M315 79Q387 96 482 59Q545 96 631 78M376 103Q436 94 480 77Q556 110 629 89M538 39Q603 78 667 65M544 59Q610 98 671 78M546 77Q598 106 673 89"
        />
      </g>
    </g>
    <g opacity=".17" fill="#bef4dc">
      <path
        d="M1240 111L1280 89L1312 86L1346 71L1360 74L1383 61L1433 72L1465 54L1510 73L1552 70L1640 109Z"
      />
      <path d="M326 111L393 90L420 96L489 68L522 84L549 73L610 91L641 79L706 107Z" opacity=".55" />
    </g>
    <g fill="none" stroke="currentColor" color="#cafbe3" opacity=".37" stroke-width="1.1">
      <path d="M1330 104V46M1420 104V28M1489 103V57" stroke-width="3" />
      <g
        v-for="(hub, i) of [
          [1330, 46, 22],
          [1420, 28, 32],
          [1489, 57, 18],
        ]"
        :transform="'translate(' + hub[0] + ' ' + hub[1] + ')rotate(' + (i * 41 - 20) + ')'"
      >
        <circle r="2" fill="currentColor" />
        <path
          v-for="j in 3"
          :transform="'rotate(' + 120 * j + ')'"
          :d="'M0 0 Q 1 -11 0 -' + hub[2] + ' Q -5 -7 0 0Z'"
          fill="currentColor"
        />
      </g>
    </g>
  </svg>
</template>
